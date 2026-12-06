package main

import (
	"bufio"
	"bytes"
	"cmp"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"maps"
	"mime"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"regexp"
	"runtime"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	xproxy "golang.org/x/net/proxy"
	"golang.org/x/sync/errgroup"
	"golang.org/x/sync/singleflight"
	"golang.org/x/time/rate"
)

var (
	bufPool              = sync.Pool{New: func() any { return make([]byte, 32*1024) }}
	upstreamFallbackOnce sync.Once
	virtualHostRewriteOnce sync.Once
	loginHost            = func() string { if v := os.Getenv("DOFUS_LOGIN_HOST"); v != "" { return v }; return "dt-proxy-production-login.ankama-games.com" }()
	ipLookupURL          = func() string { if v := os.Getenv("DOFUS_IP_LOOKUP_URL"); v != "" { return v }; return "http://ip-api.com/json/?fields=status,message,country,city,isp,org,as,query,mobile,proxy,hosting" }()
	reHeadOpen           = regexp.MustCompile(`(?i)<head[^>]*>`)
	reHeadClose          = regexp.MustCompile(`(?i)</head>`)
	reHtmlOpen           = regexp.MustCompile(`(?i)<html[^>]*>`)
	tunnelEstablished    = []byte("HTTP/1.1 200 Connection Established\r\n\r\n")
	assetProxyCursor     uint32

	stripReqHeaders = []string{
		"Proxy-Connection", "Proxy-Authenticate", "Proxy-Authorization",
		"Via", "X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto",
		"Forwarded", "X-Real-IP", "Client-IP", "X-Requested-With",
	}
	hopReqHeaders = headerSet(append(slices.Clone(stripReqHeaders),
		"Connection", "Keep-Alive", "Te", "Trailers", "Transfer-Encoding", "Upgrade")...)
	hopRespHeaders = headerSet(
		"Connection", "Keep-Alive", "Proxy-Authenticate", "Proxy-Authorization",
		"Te", "Trailers", "Transfer-Encoding", "Upgrade",
		"Content-Security-Policy", "Content-Security-Policy-Report-Only",
	)
	extMimeMap = map[string]string{
		".wasm": "application/wasm", ".json": "application/json; charset=utf-8",
		".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
		".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".js": "application/javascript; charset=utf-8",
		".css": "text/css; charset=utf-8", ".html": "text/html; charset=utf-8", ".htm": "text/html; charset=utf-8",
	}
	reMapJSONPath = regexp.MustCompile(`/maps/(\d+)\.json$`)
	reMapHeader   = regexp.MustCompile(`^\{"id":(\d+),"topNeighbourId":(-?\d+),"bottomNeighbourId":(-?\d+),"leftNeighbourId":(-?\d+),"rightNeighbourId":(-?\d+)`)
	reAtlasEntry  = regexp.MustCompile(`"(\d+)":\{([^{}]*)\}`)
	reLogURL      = regexp.MustCompile(`(?i)(?:https?|dofustouch)://[^\s"'<>]+`)
)

var (
	warmMaxDests         = 6
	prefetchMapJSONReadMax int64 = 4 << 20
	prefetchNegativeTTL       = 10 * time.Minute
	exitCooldown              = 90 * time.Second
	assetCacheTTL             = 7 * 24 * time.Hour
	prefetchCooldown          = 20 * time.Second
	prefetchQueueSize         = 1024
	prefetchMaxTilesPerMap    = 600
	gameIdleWindow            = 60 * time.Second
	firstByteProveTimeout     = 5 * time.Second
	firstClientPayloadWait    = 3 * time.Second
	pinDeadCooldown           = 30 * time.Second
)

func headerSet(keys ...string) map[string]struct{} {
	m := make(map[string]struct{}, len(keys))
	for _, k := range keys {
		m[http.CanonicalHeaderKey(k)] = struct{}{}
	}
	return m
}

type ConnDialer struct{ net.Conn }

func (d ConnDialer) Dial(_, _ string) (net.Conn, error) { return d.Conn, nil }

type GameTunnel struct {
	LastActivity atomic.Int64
	LastReceived atomic.Int64
}

func (g *GameTunnel) Touch() { g.LastActivity.Store(time.Now().UnixNano()) }

func (g *GameTunnel) TouchReceived() {
	now := time.Now().UnixNano()
	g.LastActivity.Store(now)
	g.LastReceived.Store(now)
}

func (g *GameTunnel) ReceivedSince(cutoff int64) bool {
	return g.LastReceived.Load() >= cutoff
}

type ActivityWriter struct {
	W     io.Writer
	Touch func()
}

func (a ActivityWriter) Write(b []byte) (int, error) {
	n, err := a.W.Write(b)
	if n > 0 && a.Touch != nil {
		a.Touch()
	}
	return n, err
}

type Prelude struct {
	ToServer []byte
	ToClient []byte
}

type ProxyTelemetry struct {
	mu            sync.RWMutex
	lastRTTMs     float64
	lastRTTTime   time.Time
	rttHistory    [32]float64
	rttCount      int
	rttPos        int
	connsTotal    uint64
	connsFailed   uint64
	bytesSent     uint64
	bytesRecv     uint64
	connsActive   int64
}

func (t *ProxyTelemetry) recordDial(rttMs float64, err error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.connsTotal++
	if err != nil {
		t.connsFailed++
		return
	}
	t.connsActive++
	t.lastRTTMs, t.lastRTTTime = rttMs, time.Now()
	t.rttHistory[t.rttPos] = rttMs
	t.rttPos = (t.rttPos + 1) % len(t.rttHistory)
	if t.rttCount < len(t.rttHistory) {
		t.rttCount++
	}
}

func (t *ProxyTelemetry) recordClose(sent, recv int64) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.connsActive > 0 {
		t.connsActive--
	}
	if sent > 0 {
		t.bytesSent += uint64(sent)
	}
	if recv > 0 {
		t.bytesRecv += uint64(recv)
	}
}

type TelemetrySnapshot struct {
	lastRTTMs   float64
	avgRTTMs    float64
	connsTotal  uint64
	connsFailed uint64
	bytesSent   uint64
	bytesRecv   uint64
	connsActive int64
}

func (t *ProxyTelemetry) snapshot() TelemetrySnapshot {
	t.mu.RLock()
	defer t.mu.RUnlock()
	avg := 0.0
	if t.rttCount > 0 {
		sum := 0.0
		for i := 1; i <= t.rttCount; i++ {
			sum += t.rttHistory[(t.rttPos-i+len(t.rttHistory))%len(t.rttHistory)]
		}
		avg = sum / float64(t.rttCount)
	}
	return TelemetrySnapshot{
		lastRTTMs: t.lastRTTMs, avgRTTMs: avg,
		connsTotal: t.connsTotal, connsActive: t.connsActive, connsFailed: t.connsFailed,
		bytesSent: t.bytesSent, bytesRecv: t.bytesRecv,
	}
}

type hopProbe struct {
	ok      bool
	latency time.Duration
	checked time.Time
}

type PatchOp struct {
	Op    string `json:"op"`
	Path  string `json:"path"`
	Value any    `json:"value"`
}

type Rule struct {
	Match       string    `json:"match"`
	Action      string    `json:"action"`
	Status      int       `json:"status"`
	File        string    `json:"file"`
	ContentType string    `json:"contentType"`
	Patch       []PatchOp `json:"patch"`
	Find        string    `json:"find"`
	Replace     string    `json:"replace"`
}

type ProxyServer struct {
	resolver                *Resolver
	upstreamURL, lastGood, exitURL *url.URL
	upstreams               []*url.URL
	upstreamMu, exitMu, hopMu, destMu sync.Mutex
	pinMu                   sync.Mutex
	pinDeadMu               sync.Mutex
	pinDead                 map[string]time.Time
	gameMu                  sync.Mutex
	gameConns               map[*GameTunnel]struct{}
	prefetchMu, prefetchLogMu, modsMu sync.Mutex
	exitBlockedUntil, modsChecked, modsRulesMod time.Time
	cacheHits, cacheMisses uint64
	ticks, port             int
	prefetchRadius, prefetchTilesDepth, prefetchWorkers int
	hopIdx                  map[string]hopProbe
	hopIdxPath, cacheDir, authToken, modsDir string
	serial, uuid, model, manufacturer, ua string
	glVendor, glRenderer string
	maxTextureSize, referer, refererRoot string
	hopDirty, quiet, allowDirect, prefetch, mirrorBuilt bool
	dests []string
	disguiseOnce sync.Once
	cachedDisguise string
	disguiseBytes []byte
	client       *http.Client
	telemetry    ProxyTelemetry
	prefetchPool *PrefetchPool
	prefetchSeen map[int64]time.Time
	reqLogFile, prefetchLogFile *os.File
	reqLogSize, reqLogRotateAt, clientInflight int64
	mirrorIndex map[string]struct{}
	warmSF singleflight.Group
	neg *NegativeCache
	cacheBudget *Budget
	cachePool   *BufferPool
	mirrorMu sync.Mutex
	modsRules []Rule
	modsRes []*regexp.Regexp
}

type NegativeCache struct {
	mu    sync.Mutex
	ttl   time.Duration
	items map[string]entry
}

type entry struct {
	status int
	at     time.Time
}

func NewNegativeCache(ttl time.Duration) *NegativeCache {
	if ttl <= 0 {
		ttl = 10 * time.Minute
	}
	return &NegativeCache{ttl: ttl, items: make(map[string]entry)}
}

func (n *NegativeCache) Hit(target string) (int, bool) {
	if n == nil {
		return 0, false
	}
	n.mu.Lock()
	defer n.mu.Unlock()
	e, ok := n.items[target]
	if !ok {
		return 0, false
	}
	if time.Since(e.at) > n.ttl {
		delete(n.items, target)
		return 0, false
	}
	return e.status, true
}

func (n *NegativeCache) Store(target string, status int) {
	if n == nil || (status != 403 && status != 404) {
		return
	}
	now := time.Now()
	n.mu.Lock()
	defer n.mu.Unlock()
	if len(n.items) > 4096 {
		for k, v := range n.items {
			if now.Sub(v.at) > n.ttl {
				delete(n.items, k)
			}
		}
		if len(n.items) > 4096 {
			clear(n.items)
		}
	}
	n.items[target] = entry{status: status, at: now}
}

func (n *NegativeCache) Clear(target string) {
	if n == nil {
		return
	}
	n.mu.Lock()
	delete(n.items, target)
	n.mu.Unlock()
}

type Job struct {
	Target string
	ID     int64
	Depth  int
}

type PrefetchPool struct {
	highQ    chan Job
	specQ    chan Job
	workers  int
	limit    *rate.Limiter
	fn       func(context.Context, Job)
	ctx      context.Context
	cancel   context.CancelFunc
	started  sync.Once
	closed   sync.Once
	wg       sync.WaitGroup
	mu      sync.Mutex
	inflight map[[2]interface{}]struct{}
}

func NewPrefetchPool(workers, queue int, perSecond float64, fn func(context.Context, Job)) *PrefetchPool {
	if workers < 1 {
		workers = 1
	}
	if workers > 4 {
		workers = 4
	}
	if queue < 1 {
		queue = 256
	}
	if perSecond <= 0 {
		perSecond = 8
	}
	ctx, cancel := context.WithCancel(context.Background())
	return &PrefetchPool{
		highQ:    make(chan Job, queue),
		specQ:    make(chan Job, queue),
		workers:  workers,
		limit:    rate.NewLimiter(rate.Limit(perSecond), 1),
		fn:       fn,
		ctx:      ctx,
		cancel:   cancel,
		inflight: make(map[[2]interface{}]struct{}),
	}
}

func (p *PrefetchPool) Start() {
	p.started.Do(func() {
		for i := 0; i < p.workers; i++ {
			go p.worker()
		}
	})
}

func (p *PrefetchPool) key(j Job) [2]interface{} {
	return [2]interface{}{j.Target, j.ID}
}

func (p *PrefetchPool) Submit(j Job) bool {
	if p == nil || p.fn == nil {
		return false
	}
	p.Start()
	p.mu.Lock()
	if _, seen := p.inflight[p.key(j)]; seen {
		p.mu.Unlock()
		return false
	}
	p.inflight[p.key(j)] = struct{}{}
	p.mu.Unlock()
	select {
	case p.highQ <- j:
		return true
	default:
	}
	select {
	case p.specQ <- j:
		return true
	default:
	}
	p.mu.Lock()
	delete(p.inflight, p.key(j))
	p.mu.Unlock()
	return false
}

func (p *PrefetchPool) worker() {
	for {
		select {
		case <-p.ctx.Done():
			return
		default:
		}
		var j Job
		var ok bool
		select {
		case j, ok = <-p.highQ:
		default:
			select {
			case j, ok = <-p.specQ:
			default:
				select {
				case <-p.ctx.Done():
					return
				case j, ok = <-p.highQ:
				case j, ok = <-p.specQ:
				}
			}
		}
		if !ok {
			return
		}
		p.mu.Lock()
		delete(p.inflight, p.key(j))
		p.mu.Unlock()
		p.wg.Add(1)
		runtime.Gosched()
		if err := p.limit.Wait(p.ctx); err != nil {
			p.wg.Done()
			return
		}
		p.fn(p.ctx, j)
		p.wg.Done()
	}
}

func (p *PrefetchPool) Close() {
	if p == nil {
		return
	}
	p.closed.Do(func() {
		p.cancel()
		close(p.highQ)
		close(p.specQ)
		p.wg.Wait()
	})
}

func (p *PrefetchPool) Wait(d time.Duration) {
	if p == nil {
		return
	}
	deadline := time.Now().Add(d)
	for time.Now().Before(deadline) {
		p.mu.Lock()
		remaining := len(p.inflight)
		p.mu.Unlock()
		if remaining == 0 && len(p.highQ) == 0 && len(p.specQ) == 0 {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
}

type Resolver struct {
	mu          sync.RWMutex
	cache       map[string]CacheEntry
	inflight    map[string]*lookupCall
	sf          singleflight.Group
	rr          uint64
	ttl         time.Duration
	negativeTTL time.Duration
	customDNS   string
	netResolve  *net.Resolver
}

type CacheEntry struct {
	IPs       []net.IP
	ExpiresAt time.Time
	StaleAt   time.Time
	Negative  bool
}

type lookupCall struct {
	wg  sync.WaitGroup
	ips []net.IP
	err error
}

func NewResolver(customDNS string, ttl time.Duration) *Resolver {
	return NewResolverWithNegTTL(customDNS, ttl, 30*time.Second)
}

func NewResolverWithNegTTL(customDNS string, ttl, negativeTTL time.Duration) *Resolver {
	r := &Resolver{
		cache:       make(map[string]CacheEntry, 128),
		inflight:    make(map[string]*lookupCall),
		ttl:         ttl,
		negativeTTL: negativeTTL,
		customDNS:   customDNS,
		netResolve:  net.DefaultResolver,
	}
	if customDNS != "" {
		customDNS = ensureHostPort(customDNS, "53")
		d := net.Dialer{Timeout: 3 * time.Second}
		r.netResolve = &net.Resolver{
			PreferGo: true,
			Dial: func(ctx context.Context, _, _ string) (net.Conn, error) {
				return d.DialContext(ctx, "udp", customDNS)
			},
		}
	}
	return r
}

func (r *Resolver) pickIP(ips []net.IP) []net.IP {
	if len(ips) <= 1 {
		return slices.Clone(ips)
	}
	r.mu.Lock()
	idx := r.rr % uint64(len(ips))
	r.rr++
	r.mu.Unlock()
	return []net.IP{ips[idx]}
}

func (r *Resolver) Lookup(ctx context.Context, host string) ([]net.IP, error) {
	if h, _, err := net.SplitHostPort(host); err == nil {
		host = h
	}
	if ip := net.ParseIP(host); ip != nil {
		return []net.IP{ip}, nil
	}
	now := time.Now()
	r.mu.RLock()
	entry, found := r.cache[host]
	r.mu.RUnlock()
	if found && now.Before(entry.ExpiresAt) {
		if now.Before(entry.StaleAt) {
			return r.pickIP(entry.IPs), nil
		}
		if !entry.Negative {
			go r.refreshInBackground(ctx, host)
		}
		return r.pickIP(entry.IPs), nil
	}
	v, err, _ := r.sf.Do(host, func() (any, error) {
		ips, err := r.netResolve.LookupIP(ctx, "ip4", host)
		if err != nil && r.netResolve != net.DefaultResolver {
			ips, err = net.DefaultResolver.LookupIP(ctx, "ip4", host)
		}
		r.mu.Lock()
		defer r.mu.Unlock()
		if len(r.cache) >= 1024 {
			maps.DeleteFunc(r.cache, func(_ string, e CacheEntry) bool { return now.After(e.ExpiresAt) })
			if len(r.cache) >= 1024 {
				clear(r.cache)
			}
		}
		if err == nil {
			staleAt := time.Duration(float64(r.ttl) * 0.8)
			r.cache[host] = CacheEntry{IPs: ips, ExpiresAt: now.Add(r.ttl), StaleAt: now.Add(staleAt)}
		} else {
			r.cache[host] = CacheEntry{Negative: true, ExpiresAt: now.Add(r.negativeTTL), StaleAt: now.Add(r.negativeTTL)}
		}
		return ips, err
	})
	if err != nil {
		return nil, err
	}
	return r.pickIP(v.([]net.IP)), nil
}

func (r *Resolver) refreshInBackground(ctx context.Context, host string) {
	ips, err := r.netResolve.LookupIP(ctx, "ip4", host)
	if err != nil && r.netResolve != net.DefaultResolver {
		ips, err = net.DefaultResolver.LookupIP(ctx, "ip4", host)
	}
	now := time.Now()
	r.mu.Lock()
	defer r.mu.Unlock()
	if err == nil {
		staleAt := time.Duration(float64(r.ttl) * 0.8)
		r.cache[host] = CacheEntry{IPs: ips, ExpiresAt: now.Add(r.ttl), StaleAt: now.Add(staleAt)}
	} else {
		r.cache[host] = CacheEntry{Negative: true, ExpiresAt: now.Add(r.negativeTTL), StaleAt: now.Add(r.negativeTTL)}
	}
}

func (r *Resolver) ResolveAddr(ctx context.Context, addr, defPort string) string {
	host, portStr, err := net.SplitHostPort(addr)
	if err != nil {
		host, portStr = addr, defPort
	}
	if r != nil {
		if ips, err := r.Lookup(ctx, host); err == nil && len(ips) > 0 {
			return net.JoinHostPort(ips[0].String(), portStr)
		}
	}
	return addr
}

func ensureHostPort(addr, defPort string) string {
	if !strings.Contains(addr, ":") {
		return addr + ":" + defPort
	}
	return addr
}

func stripWebViewTokens(ua string) string {
	var b strings.Builder
	b.Grow(len(ua))
	for i := 0; i < len(ua); {
		if ua[i] == ';' {
			j := i + 1
			for j < len(ua) && (ua[j] == ' ' || ua[j] == '\t') {
				j++
			}
			if j+1 < len(ua) && (ua[j]|0x20) == 'w' && (ua[j+1]|0x20) == 'v' && !isTokenCharUA(ua, j+2) {
				i = j + 2
				continue
			}
		}
		if (ua[i]|0x20) == 'v' && len(ua)-i >= 8 && strings.EqualFold(ua[i:i+8], "Version/") {
			j := i + 8
			for j < len(ua) && (ua[j] == '.' || (ua[j] >= '0' && ua[j] <= '9')) {
				j++
			}
			if j > i+8 {
				for j < len(ua) && strings.IndexByte(" \t\n\r\f\v", ua[j]) >= 0 {
					j++
				}
				i = j
				continue
			}
		}
		b.WriteByte(ua[i])
		i++
	}
	return b.String()
}

func isTokenCharUA(s string, i int) bool {
	if i >= len(s) {
		return false
	}
	c := s[i]
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-'
}

func isCacheAssetURL(u string) bool {
	if strings.Contains(u, "/assets/") {
		return true
	}
	dot := strings.LastIndexByte(u, '.')
	if dot < 0 {
		return false
	}
	switch asciiLower(u[dot+1:]) {
	case "png", "jpg", "mp3", "ogg", "zip", "pak", "dat", "jpeg", "webp", "wasm", "json":
		return true
	}
	return false
}

func parseUpstreamProxy(raw string) *url.URL {
	if raw = strings.TrimSpace(raw); raw == "" {
		return nil
	}
	scheme, rest := "http", raw
	if s, r, ok := strings.Cut(raw, "://"); ok {
		scheme, rest = strings.ToLower(s), r
	}
	if !strings.Contains(rest, "@") {
		if p := strings.Split(rest, ":"); len(p) == 4 {
			return &url.URL{Scheme: scheme, Host: p[0] + ":" + p[1], User: url.UserPassword(p[2], p[3])}
		}
	}
	u, _ := url.Parse(scheme + "://" + rest)
	return u
}

// redactUpstreamChain keeps endpoint diagnostics useful without writing proxy
// usernames or passwords to logs. Chains are comma-delimited by configuration.
func redactUpstreamChain(raw string) string {
	parts := strings.Split(raw, ",")
	for i, part := range parts {
		trimmed := strings.TrimSpace(part)
		if parsed := parseUpstreamProxy(trimmed); parsed != nil {
			parts[i] = parsed.Redacted()
			continue
		}
		// Keep malformed values diagnosable while removing authority userinfo
		// even when url.Parse rejected the rest of the candidate.
		start := 0
		if scheme, _, ok := strings.Cut(trimmed, "://"); ok {
			start = len(scheme) + 3
		}
		if at := strings.IndexByte(trimmed[start:], '@'); at >= 0 {
			parts[i] = trimmed[:start] + trimmed[start+at+1:]
		} else {
			parts[i] = trimmed
		}
	}
	return strings.Join(parts, ",")
}

// redactURLsForLog removes URL query and fragment data and proxy userinfo from
// diagnostic text. CDN URLs can carry signed query values just like callbacks.
func redactURLsForLog(text string) string {
	return reLogURL.ReplaceAllStringFunc(text, func(raw string) string {
		if end := strings.IndexAny(raw, "?#"); end >= 0 {
			raw = raw[:end]
		}
		schemeEnd := strings.Index(raw, "://")
		if schemeEnd < 0 {
			return raw
		}
		authorityStart := schemeEnd + 3
		authorityEnd := strings.IndexByte(raw[authorityStart:], '/')
		if authorityEnd < 0 {
			authorityEnd = len(raw)
		} else {
			authorityEnd += authorityStart
		}
		if at := strings.LastIndexByte(raw[authorityStart:authorityEnd], '@'); at >= 0 {
			at += authorityStart
			return raw[:authorityStart] + "[redacted]@" + raw[at+1:]
		}
		return raw
	})
}

func upstreamReachable(u *url.URL, timeout time.Duration) (bool, error) {
	conn, err := net.DialTimeout("tcp", ensureHostPort(u.Host, "1080"), timeout)
	if err != nil {
		return false, err
	}
	_ = conn.Close()
	return true, nil
}

type Budget struct {
	mu   sync.Mutex
	max  int64
	used int64
}

func NewBudget(max int64) *Budget {
	if max <= 0 {
		max = 200 << 20
	}
	return &Budget{max: max}
}

func (b *Budget) Max() int64 {
	if b == nil {
		return 200 << 20
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.max
}

func (b *Budget) Used() int64 {
	if b == nil {
		return 0
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.used
}

func (b *Budget) Reserve(n int64) int64 {
	if b == nil || n <= 0 {
		return 0
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	left := b.max - b.used
	if left <= 0 {
		return 0
	}
	if n > left {
		n = left
	}
	b.used += n
	return n
}

func (b *Budget) Release(n int64) {
	if b == nil || n <= 0 {
		return
	}
	b.mu.Lock()
	b.used -= n
	if b.used < 0 {
		b.used = 0
	}
	b.mu.Unlock()
}

func (b *Budget) HighWatermark() int64 {
	return int64(float64(b.Max()) * 0.85)
}

func (b *Budget) ShedOrBypass(requested int64) bool {
	if b == nil {
		return false
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	high := int64(float64(b.max) * 0.85)
	return b.used >= high || (requested > 0 && b.used+requested > b.max)
}

func (b *Budget) ReserveWithCleanup(n int64) (int64, func()) {
	granted := b.Reserve(n)
	if granted <= 0 {
		return 0, func() {}
	}
	var once sync.Once
	return granted, func() {
		once.Do(func() {
			b.Release(granted)
		})
	}
}

func (b *Budget) ReserveExact(n int64) (func(), bool) {
	if b == nil || n <= 0 {
		return func() {}, false
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.used+n > b.max {
		return func() {}, false
	}
	b.used += n
	var once sync.Once
	return func() {
		once.Do(func() {
			b.Release(n)
		})
	}, true
}

func (b *Budget) Track(n int64) func() {
	if b == nil {
		return func() {}
	}
	if n <= 0 {
		n = 1 << 20
	}
	b.mu.Lock()
	b.used += n
	b.mu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() { b.Release(n) })
	}
}

type BufferPool struct {
	pool sync.Pool
	size int
}

func NewBufferPool(size int) *BufferPool {
	if size <= 0 {
		size = 64 << 10
	}
	return &BufferPool{
		size: size,
		pool: sync.Pool{New: func() any { return make([]byte, size) }},
	}
}

func (p *BufferPool) Get() []byte {
	if p == nil {
		return make([]byte, 64<<10)
	}
	b := p.pool.Get().([]byte)
	if cap(b) < p.size {
		return make([]byte, p.size)
	}
	return b[:p.size]
}

func (p *BufferPool) Put(b []byte) {
	if p == nil || b == nil || cap(b) < p.size {
		return
	}
	p.pool.Put(b[:p.size])
}

const UnknownLengthReservation int64 = 1 << 20
const MaxCopyBytes int64 = 1 << 30

func CopyBounded(dst io.Writer, src io.Reader, budget *Budget, pool *BufferPool, max int64) (int64, error) {
	limit := max
	if limit <= 0 || limit > MaxCopyBytes {
		limit = MaxCopyBytes
	}
	tracked := max
	if tracked <= 0 {
		tracked = UnknownLengthReservation
	}
	release := budget.Track(tracked)
	defer release()
	buf := pool.Get()
	defer pool.Put(buf)
	n, err := io.CopyBuffer(dst, io.LimitReader(src, limit), buf)
	if err == nil && limit == MaxCopyBytes && n == limit {
		var probe [1]byte
		if k, _ := src.Read(probe[:]); k > 0 {
			return n, fmt.Errorf("body exceeded %d-byte copy ceiling", MaxCopyBytes)
		}
	}
	return n, err
}

func AtomicReplaceFile(src, dst string) error {
	if err := os.Rename(src, dst); err == nil {
		return nil
	}
	var err error
	for attempt := 0; attempt < 3; attempt++ {
		time.Sleep(20 * time.Millisecond)
		_ = os.Remove(dst)
		if err = os.Rename(src, dst); err == nil {
			return nil
		}
	}
	oldPath := dst + ".old." + fmt.Sprint(time.Now().UnixNano())
	if os.Rename(dst, oldPath) == nil {
		_ = os.Remove(oldPath)
		if os.Rename(src, dst) == nil {
			return nil
		}
	}
	return err
}

func DetectMimeType(path string) string {
	ext := strings.ToLower(filepath.Ext(path))
	if m, ok := extMimeMap[ext]; ok {
		return m
	}
	if mt := mime.TypeByExtension(ext); mt != "" {
		return mt
	}
	return "application/octet-stream"
}

func ReadFileLimited(path string, maxBytes int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return io.ReadAll(io.LimitReader(f, maxBytes))
}

func AssetPath(dir, target string) string {
	sum := sha256.Sum256([]byte(target))
	return filepath.Join(dir, hex.EncodeToString(sum[:16]))
}

func MirrorRelPath(target string) string {
	u, err := url.Parse(target)
	if err != nil || (u.Scheme != "https" && u.Scheme != "http") || u.Host == "" {
		return ""
	}
	host := strings.ToLower(u.Hostname())
	if host == "" || strings.ContainsAny(host, `<>:"|?*\`) || u.Path == "" || u.Path == "/" ||
		strings.Contains(u.Path, "..") || strings.ContainsAny(u.Path, `<>:"|*\`) {
		return ""
	}
	return host + u.Path
}

func MirrorPathFor(dir, target string) string {
	if dir == "" {
		return ""
	}
	if rel := MirrorRelPath(target); rel != "" {
		return filepath.Join(dir, "files", filepath.FromSlash(rel))
	}
	return ""
}

func isLoopbackHost(h string) bool {
	h = strings.ToLower(strings.TrimSpace(h))
	if h == "localhost" || h == "::1" || h == "0.0.0.0" {
		return true
	}
	addr, err := netip.ParseAddr(h)
	return err == nil && addr.IsLoopback()
}

type hopDiskEntry struct {
	Ok      bool  `json:"ok"`
	Latency int64 `json:"latency_ms"`
	At      int64 `json:"at"`
}

func hopIndexPath(cacheDir string) string {
	if cacheDir == "" {
		return ""
	}
	return filepath.Join(cacheDir, "hop_index.json")
}

func (p *ProxyServer) loadHopIndex() {
	if p.hopIdxPath == "" {
		return
	}
	raw, err := os.ReadFile(p.hopIdxPath)
	if err != nil {
		return
	}
	var stored map[string]hopDiskEntry
	if json.Unmarshal(raw, &stored) != nil {
		return
	}
	p.hopMu.Lock()
	if p.hopIdx == nil {
		p.hopIdx = map[string]hopProbe{}
	}
	for k, v := range stored {
		p.hopIdx[k] = hopProbe{ok: v.Ok, latency: time.Duration(v.Latency) * time.Millisecond, checked: time.Unix(v.At, 0)}
	}
	p.hopMu.Unlock()
	if len(stored) > 0 {
		log.Printf("[UPSTREAM] loaded %d hop measurement(s) from %s", len(stored), p.hopIdxPath)
	}
}

func (p *ProxyServer) saveHopIndex() {
	if p.hopIdxPath == "" {
		return
	}
	p.hopMu.Lock()
	if !p.hopDirty || len(p.hopIdx) == 0 {
		p.hopMu.Unlock()
		return
	}
	out := make(map[string]hopDiskEntry, len(p.hopIdx))
	for k, v := range p.hopIdx {
		out[k] = hopDiskEntry{Ok: v.ok, Latency: v.latency.Milliseconds(), At: v.checked.Unix()}
	}
	p.hopDirty = false
	p.hopMu.Unlock()
	if raw, err := json.Marshal(out); err == nil {
		tmp := p.hopIdxPath + ".tmp"
		if os.WriteFile(tmp, raw, 0o644) == nil {
			if err := os.Rename(tmp, p.hopIdxPath); err != nil {
				log.Printf("[PROXY] rename hop index: %v", err)
			}
		}
	}
}

func (p *ProxyServer) validateExitAtStartup() {
	exit := p.exitURL
	if exit == nil {
		return
	}
	hops := p.hopOrder()
	if len(hops) == 0 {
		log.Printf("[UPSTREAM] fixed exit %s dropped: no hop available to reach it", exit.Redacted())
		p.exitURL = nil
		return
	}
	if isLoopbackHost(exit.Hostname()) && slices.ContainsFunc(hops, func(h *url.URL) bool { return h != nil && !isLoopbackHost(h.Hostname()) }) {
		log.Printf("[UPSTREAM] fixed exit %s is local; a remote hop cannot reach it (it would dial its own localhost). Use it as the plain upstream instead of an exit.", exit.Redacted())
		p.exitURL = nil
		return
	}
	probeDest := net.JoinHostPort(loginHost, "443")
	hops = hops[:min(len(hops), 2)]
	found := make(chan *url.URL, len(hops))
	for _, hop := range hops {
		go func(hop *url.URL) {
			if conn, err := p.openViaHop(hop, exit, probeDest, 3*time.Second); err == nil {
				_ = conn.Close()
				found <- hop
			}
		}(hop)
	}
	select {
	case hop := <-found:
		log.Printf("[UPSTREAM] fixed exit %s carries %s through %s", exit.Redacted(), loginHost, hop.Redacted())
	case <-time.After(3500 * time.Millisecond):
		log.Printf("[UPSTREAM] fixed exit %s dropped: no hop could carry a request through it. Using the plain chain.", exit.Redacted())
		p.exitURL = nil
	}
}

func (p *ProxyServer) recordHop(hop *url.URL, ok bool, took time.Duration) {
	if hop == nil {
		return
	}
	p.hopMu.Lock()
	if p.hopIdx == nil {
		p.hopIdx = map[string]hopProbe{}
	}
	p.hopIdx[hop.String()] = hopProbe{ok: ok, latency: took, checked: time.Now()}
	p.hopDirty = true
	p.hopMu.Unlock()
}

func raceDials(n int, dialFn func(i int) (net.Conn, error)) (net.Conn, int, error) {
	type res struct {
		conn net.Conn
		idx  int
		err  error
	}
	ch := make(chan res, n)
	for i := 0; i < n; i++ {
		go func(i int) {
			c, err := dialFn(i)
			ch <- res{c, i, err}
		}(i)
	}
	var lastErr error
	for i := 0; i < n; i++ {
		r := <-ch
		if r.err == nil {
			go func(rem int) {
				for j := 0; j < rem; j++ {
					if late := <-ch; late.conn != nil {
						_ = late.conn.Close()
					}
				}
			}(n - i - 1)
			return r.conn, r.idx, nil
		}
		lastErr = r.err
	}
	return nil, -1, lastErr
}

func (p *ProxyServer) dialViaExit(ctx context.Context, exit *url.URL, dest string, timeout time.Duration) (net.Conn, *url.URL, error) {
	p.rememberDest(dest)
	hops := p.hopOrder()
	if len(hops) == 0 {
		conn, err := p.dialOne(exit, dest, dest, timeout)
		if err != nil {
			return nil, nil, err
		}
		return conn, exit, nil
	}
	hops = hops[:min(len(hops), 4)]
	conn, _, err := raceDials(len(hops), func(i int) (net.Conn, error) {
		return p.openViaHop(hops[i], exit, dest, timeout)
	})
	if err != nil {
		return nil, nil, cmp.Or(err, errors.New("no hop could reach the exit"))
	}
	p.setPinnedUpstream(exit)
	return conn, exit, nil
}

func (p *ProxyServer) dialUpstreamAny(ctx context.Context, dest string, timeout time.Duration) (net.Conn, *url.URL, error) {
	socksTarget := p.resolver.ResolveAddr(ctx, dest, "443")
	p.upstreamMu.Lock()
	preferred := p.lastGood
	p.upstreamMu.Unlock()

	if preferred == nil && isGameDestination(dest) {
		p.pinMu.Lock()
		p.upstreamMu.Lock()
		preferred = p.lastGood
		p.upstreamMu.Unlock()
		if preferred == nil {
			conn, winner, err := p.establishPin(ctx, dest, socksTarget, timeout, nil, false)
			p.pinMu.Unlock()
			return conn, winner, err
		}
		p.pinMu.Unlock()
	}

	if preferred != nil {
		started := time.Now()
		conn, err := p.dialOne(preferred, dest, socksTarget, timeout)
		p.recordHop(preferred, err == nil, time.Since(started))
		if err == nil {
			return conn, preferred, nil
		}
		if isGameDestination(dest) {
			conn, winner, moved, rerr := p.recoverPin(ctx, dest, socksTarget, timeout, preferred)
			if moved {
				if rerr == nil {
					return conn, winner, nil
				}
				return nil, nil, rerr
			}
			live := p.liveGameSessions(gameIdleWindow)
			log.Printf("[UPSTREAM] pinned egress %s failed for %s with %d live game connection(s); refusing to move the exit IP mid-session (%v)",
				preferred.Redacted(), dest, live, err)
			return nil, nil, err
		}
		rest := make([]*url.URL, 0, len(p.upstreams))
		for _, u := range p.upstreams {
			if u != nil && u.String() != preferred.String() {
				rest = append(rest, u)
			}
		}
		if len(rest) == 0 {
			return nil, nil, err
		}
		log.Printf("[UPSTREAM] pinned egress %s failed for background %s; using another hop (the session pin does not move)", preferred.Redacted(), dest)
		return p.raceUpstreams(ctx, rest, dest, socksTarget, timeout)
	}
	return p.raceUpstreams(ctx, p.upstreams, dest, socksTarget, timeout)
}

func (p *ProxyServer) dialOne(u *url.URL, dest, socksTarget string, timeout time.Duration) (net.Conn, error) {
	if u == nil {
		return nil, fmt.Errorf("nil upstream")
	}
	if strings.HasPrefix(strings.ToLower(u.Scheme), "socks5") {
		base := &net.Dialer{Timeout: timeout, KeepAlive: 30 * time.Second}
		dialer, err := xproxy.SOCKS5("tcp", ensureHostPort(u.Host, "1080"), func() *xproxy.Auth {
			if u == nil || u.User == nil {
				return nil
			}
			pass, _ := u.User.Password()
			return &xproxy.Auth{User: u.User.Username(), Password: pass}
		}(), base)
		if err != nil {
			return nil, err
		}
		if cd, ok := dialer.(xproxy.ContextDialer); ok {
			ctx, cancel := context.WithTimeout(context.Background(), timeout)
			defer cancel()
			return cd.DialContext(ctx, "tcp", socksTarget)
		}
		return dialer.Dial("tcp", socksTarget)
	}
	return p.dialUpstreamHttp(u, dest, timeout)
}

func (p *ProxyServer) dialUpstreamHttp(u *url.URL, dest string, timeout time.Duration) (net.Conn, error) {
	defPort := "80"
	if strings.EqualFold(u.Scheme, "https") {
		defPort = "443"
	}
	conn, err := net.DialTimeout("tcp", ensureHostPort(u.Host, defPort), timeout)
	if err != nil {
		return nil, err
	}
	if err := conn.SetDeadline(time.Now().Add(timeout)); err != nil {
		_ = conn.Close()
		return nil, err
	}
	defer func() { _ = conn.SetDeadline(time.Time{}) }()
	auth := ""
	if u != nil && u.User != nil {
		auth = "Proxy-Authorization: Basic " + base64.StdEncoding.EncodeToString([]byte(u.User.String())) + "\r\n"
	}
	req := fmt.Sprintf("CONNECT %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: %s\r\n%s\r\n", dest, dest, p.ua, auth)
	if _, err := io.WriteString(conn, req); err != nil {
		_ = conn.Close()
		return nil, err
	}
	return conn, readConnectResponse(conn)
}

func readConnectResponse(conn net.Conn) error {
	var buf [1]byte
	var cur []byte
	for total := 0; total <= 8192; {
		if _, err := conn.Read(buf[:]); err != nil {
			return err
		}
		total++
		switch buf[0] {
		case '\r':
		case '\n':
			if len(cur) == 0 {
				return nil
			}
			if s := string(cur); strings.HasPrefix(s, "HTTP/") {
				if f := strings.Fields(s); len(f) >= 2 && f[1] != "200" {
					return fmt.Errorf("proxy answered %s", s)
				}
			}
			cur = cur[:0]
		default:
			cur = append(cur, buf[0])
		}
	}
	return errors.New("CONNECT reply too long")
}

func connectThrough(conn net.Conn, scheme, host string, port int, userinfo, ua string) error {
	dest := net.JoinHostPort(host, strconv.Itoa(port))
	if strings.HasPrefix(strings.ToLower(scheme), "socks5") {
		if err := conn.SetDeadline(time.Now().Add(6 * time.Second)); err != nil {
			return err
		}
		defer func() { _ = conn.SetDeadline(time.Time{}) }()
		var auth *xproxy.Auth
		if userinfo != "" {
			user, pass, _ := strings.Cut(userinfo, ":")
			auth = &xproxy.Auth{User: user, Password: pass}
		}
		d, err := xproxy.SOCKS5("tcp", "0.0.0.0:0", auth, ConnDialer{conn})
		if err != nil {
			return err
		}
		_, err = d.Dial("tcp", dest)
		return err
	}
	if err := conn.SetDeadline(time.Now().Add(6 * time.Second)); err != nil {
		return err
	}
	defer func() { _ = conn.SetDeadline(time.Time{}) }()
	auth := ""
	if userinfo != "" {
		auth = "Proxy-Authorization: Basic " + base64.StdEncoding.EncodeToString([]byte(userinfo)) + "\r\n"
	}
	req := fmt.Sprintf("CONNECT %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: %s\r\n%s\r\n", dest, dest, ua, auth)
	if _, err := io.WriteString(conn, req); err != nil {
		return err
	}
	return readConnectResponse(conn)
}

func (p *ProxyServer) rememberDest(dest string) {
	p.destMu.Lock()
	defer p.destMu.Unlock()
	if slices.Contains(p.dests, dest) {
		return
	}
	if len(p.dests) >= warmMaxDests {
		p.dests = p.dests[1:]
	}
	p.dests = append(p.dests, dest)
}

func (p *ProxyServer) hopOrder() []*url.URL {
	exit := p.exitURL
	p.hopMu.Lock()
	defer p.hopMu.Unlock()
	var good, unknown, bad []*url.URL
	for _, u := range p.upstreams {
		if u == nil || (exit != nil && u.String() == exit.String()) {
			continue
		}
		switch pr, seen := p.hopIdx[u.String()]; {
		case !seen:
			unknown = append(unknown, u)
		case pr.ok:
			good = append(good, u)
		default:
			bad = append(bad, u)
		}
	}
	slices.SortStableFunc(good, func(a, b *url.URL) int {
		return cmp.Compare(p.hopIdx[a.String()].latency, p.hopIdx[b.String()].latency)
	})
	return slices.Concat(good, unknown, bad)
}

func (p *ProxyServer) openViaHop(hop, exit *url.URL, dest string, timeout time.Duration) (net.Conn, error) {
	exitPort := 1080
	if n, err := strconv.Atoi(exit.Port()); err == nil && n > 0 {
		exitPort = n
	}
	targetHost, targetPortStr, err := net.SplitHostPort(dest)
	if err != nil {
		targetHost, targetPortStr = dest, "443"
	}
	targetPort := 443
	if n, err := strconv.Atoi(targetPortStr); err == nil && n > 0 && n <= 65535 {
		targetPort = n
	}
	exitAddr := net.JoinHostPort(exit.Hostname(), strconv.Itoa(exitPort))
	started := time.Now()
	conn, err := p.dialOne(hop, exitAddr, exitAddr, timeout)
	if err != nil {
		p.recordHop(hop, false, time.Since(started))
		return nil, err
	}
	if err = connectThrough(conn, exit.Scheme, targetHost, targetPort, func() string { if exit != nil && exit.User != nil { return exit.User.String() }; return "" }(), p.ua); err != nil {
		_ = conn.Close()
		p.recordHop(hop, false, time.Since(started))
		return nil, err
	}
	p.recordHop(hop, true, time.Since(started))
	return conn, nil
}

func (p *ProxyServer) establishPin(ctx context.Context, dest, socksTarget string, timeout time.Duration, skip *url.URL, resume bool) (net.Conn, *url.URL, error) {
	order, why := p.pinCandidates(skip)
	if len(order) == 0 {
		return nil, nil, fmt.Errorf("no upstream configured")
	}
	first := order[0]
	started := time.Now()
	conn, err := p.dialOne(first, dest, socksTarget, timeout)
	p.recordHop(first, err == nil, time.Since(started))
	if err == nil {
		p.setPinnedUpstream(first)
		p.logPin(first, resume, why)
		return conn, first, nil
	}
	p.markPinDead(first)
	if len(order) == 1 {
		return nil, nil, err
	}
	log.Printf("[UPSTREAM] %s %s did not carry the first dial (%v); choosing another", why, first.Redacted(), err)
	conn, winner, rerr := p.raceUpstreams(ctx, order[1:], dest, socksTarget, timeout)
	if rerr != nil {
		return nil, nil, rerr
	}
	p.setPinnedUpstream(winner)
	p.logPin(winner, resume, "the first choice was unreachable")
	return conn, winner, nil
}

func (p *ProxyServer) pinCandidates(skip *url.URL) ([]*url.URL, string) {
	order := make([]*url.URL, 0, len(p.upstreams))
	for _, u := range p.upstreams {
		if u == nil || (skip != nil && u.String() == skip.String()) || p.pinRecentlyDead(u) {
			continue
		}
		order = append(order, u)
	}
	if len(order) > 0 {
		why := "the supervisor's pick"
		if skip != nil {
			why = "the dead address was skipped"
		}
		return order, why
	}
	for _, u := range p.upstreams {
		if u != nil {
			order = append(order, u)
		}
	}
	if len(order) > 0 {
		return order, "every hop was cooling down; retrying the chain"
	}
	return nil, "no upstream configured"
}

func (p *ProxyServer) logPin(winner *url.URL, resume bool, why string) {
	if resume {
		log.Printf("[UPSTREAM] session egress re-pinned to %s (%s; the previous address is dead and no game traffic is live — this is a new session)", winner.Redacted(), why)
		return
	}
	log.Printf("[UPSTREAM] session egress pinned to %s (%s; one address for this session)", winner.Redacted(), why)
}

func (p *ProxyServer) markPinDead(u *url.URL) {
	if u == nil {
		return
	}
	key := u.String()
	p.pinDeadMu.Lock()
	if p.pinDead == nil {
		p.pinDead = make(map[string]time.Time)
	}
	p.pinDead[key] = time.Now().Add(pinDeadCooldown)
	p.pinDeadMu.Unlock()
}

func (p *ProxyServer) pinRecentlyDead(u *url.URL) bool {
	if u == nil {
		return false
	}
	key := u.String()
	now := time.Now()
	p.pinDeadMu.Lock()
	until, ok := p.pinDead[key]
	if ok && !now.Before(until) {
		delete(p.pinDead, key)
		ok = false
	}
	p.pinDeadMu.Unlock()
	return ok
}

func (p *ProxyServer) recoverPin(ctx context.Context, dest, socksTarget string, timeout time.Duration, dead *url.URL) (net.Conn, *url.URL, bool, error) {
	p.pinMu.Lock()
	defer p.pinMu.Unlock()

	if p.liveGameSessions(gameIdleWindow) > 0 {
		return nil, nil, false, nil
	}

	p.markPinDead(dead)

	p.upstreamMu.Lock()
	current := p.lastGood
	p.upstreamMu.Unlock()

	if current == nil {
		conn, winner, err := p.establishPin(ctx, dest, socksTarget, timeout, dead, true)
		return conn, winner, true, err
	}
	if dead != nil && current.String() != dead.String() {
		started := time.Now()
		conn, err := p.dialOne(current, dest, socksTarget, timeout)
		p.recordHop(current, err == nil, time.Since(started))
		if err != nil {
			p.markPinDead(current)
		}
		return conn, current, true, err
	}

	log.Printf("[UPSTREAM] pinned egress %s is dead and no game traffic is live; the session it protected is gone, so a new one may use another address", current.Redacted())
	p.upstreamMu.Lock()
	p.lastGood = nil
	p.upstreamMu.Unlock()
	conn, winner, err := p.establishPin(ctx, dest, socksTarget, timeout, current, true)
	return conn, winner, true, err
}

func (p *ProxyServer) setPinnedUpstream(u *url.URL) {
	if u == nil {
		return
	}
	p.upstreamMu.Lock()
	if p.lastGood == nil {
		p.lastGood = u
	}
	p.upstreamMu.Unlock()
}

func (p *ProxyServer) registerGameTunnelFor(dest string) (*GameTunnel, func()) {
	if !gameSessionDestination(dest) {
		return nil, func() {}
	}
	return p.registerGameTunnel()
}

func (p *ProxyServer) registerGameTunnel() (*GameTunnel, func()) {
	t := &GameTunnel{}
	p.gameMu.Lock()
	if p.gameConns == nil {
		p.gameConns = make(map[*GameTunnel]struct{})
	}
	p.gameConns[t] = struct{}{}
	p.gameMu.Unlock()
	return t, func() {
		p.gameMu.Lock()
		delete(p.gameConns, t)
		p.gameMu.Unlock()
	}
}

func (p *ProxyServer) liveGameSessions(window time.Duration) int {
	cutoff := time.Now().Add(-window).UnixNano()
	p.gameMu.Lock()
	defer p.gameMu.Unlock()
	live := 0
	for t := range p.gameConns {
		if t.ReceivedSince(cutoff) {
			live++
		}
	}
	return live
}

func isGameDestination(dest string) bool {
	host := destinationHost(dest)
	if host == "dofus.local" || host == "dofus.localhost" {
		return true
	}
	for _, suffix := range []string{".ankama.com", ".ankama-games.com", ".dofus-touch.com"} {
		if strings.HasSuffix(host, suffix) {
			return true
		}
	}
	return false
}

func destinationHost(dest string) string {
	host := dest
	if h, _, err := net.SplitHostPort(dest); err == nil {
		host = h
	}
	return strings.ToLower(strings.TrimSuffix(host, "."))
}

func gameSessionDestination(dest string) bool {
	host := destinationHost(dest)
	return host == "dofus.local" || host == "dofus.localhost"
}

func (p *ProxyServer) raceUpstreams(ctx context.Context, order []*url.URL, dest, socksTarget string, timeout time.Duration) (net.Conn, *url.URL, error) {
	if len(order) == 0 {
		return nil, nil, fmt.Errorf("no upstream configured")
	}
	conn, idx, err := raceDials(len(order), func(i int) (net.Conn, error) {
		u := order[i]
		started := time.Now()
		c, err := p.dialOne(u, dest, socksTarget, timeout)
		p.recordHop(u, err == nil, time.Since(started))
		return c, err
	})
	if err != nil {
		return nil, nil, cmp.Or(err, fmt.Errorf("no upstream configured"))
	}
	return conn, order[idx], nil
}

func (p *ProxyServer) dialUpstreamOrDirect(ctx context.Context, dest string) (net.Conn, error) {
	start := time.Now()
	conn, err := p.doDial(ctx, dest)
	p.telemetry.recordDial(float64(time.Since(start).Microseconds())/1000.0, err)
	return conn, err
}

func (p *ProxyServer) dialDirect(ctx context.Context, dest string) (net.Conn, error) {
	target := p.resolver.ResolveAddr(ctx, dest, "443")
	return (&net.Dialer{Timeout: 5 * time.Second, KeepAlive: 30 * time.Second}).DialContext(ctx, "tcp", target)
}

func (p *ProxyServer) doDial(ctx context.Context, dest string) (net.Conn, error) {
	if host, port, err := net.SplitHostPort(dest); err == nil {
		if h := strings.ToLower(host); h == "dofus.local" || h == "dofus.localhost" {
			mapped := net.JoinHostPort(loginHost, port)
			virtualHostRewriteOnce.Do(func() {
				log.Printf("[ROUTE] %s -> %s (the client resolved its socket against the page origin)", dest, mapped)
			})
			dest = mapped
		}
	}
	if p.exitURL != nil {
		p.exitMu.Lock()
		blocked := time.Now().Before(p.exitBlockedUntil)
		p.exitMu.Unlock()
		if !blocked {
			if conn, _, err := p.dialViaExit(ctx, p.exitURL, dest, 6*time.Second); err == nil {
				return conn, nil
			} else {
				p.exitMu.Lock()
				p.exitBlockedUntil = time.Now().Add(exitCooldown)
				p.exitMu.Unlock()
				if isGameDestination(dest) {
					log.Printf("[UPSTREAM] fixed exit %s unreachable (%v); refusing to dial %s over a different address", p.exitURL.Redacted(), err, dest)
					return nil, fmt.Errorf("fixed exit %s unavailable; refusing to change the session's exit IP: %w", p.exitURL.Redacted(), err)
				}
				log.Printf("[UPSTREAM] fixed exit %s unreachable through any hop (%v); background traffic uses the plain chain for the next %s",
					p.exitURL.Redacted(), err, exitCooldown)
			}
		} else if isGameDestination(dest) {
			return nil, fmt.Errorf("fixed exit %s is cooling down after a failure; refusing to dial %s over a different address", p.exitURL.Redacted(), dest)
		}
	}
	if p.upstreamURL != nil {
		if len(p.upstreams) > 0 {
			var err error
			for attempt := 0; attempt < 3; attempt++ {
				if attempt > 0 {
					time.Sleep(time.Duration(attempt) * 1500 * time.Millisecond)
				}
				if conn, _, dialErr := p.dialUpstreamAny(ctx, dest, 6*time.Second); dialErr == nil {
					return conn, nil
				} else {
					err = dialErr
				}
			}
			if p.allowDirect {
				upstreamFallbackOnce.Do(func() {
					log.Printf("[UPSTREAM] dial to %s via %s failed (%v); -allow-direct is set, so falling back to a DIRECT connection. Ankama will see this machine's real IP.",
						dest, p.upstreamURL.Redacted(), err)
				})
				return p.dialDirect(ctx, dest)
			}
			upstreamFallbackOnce.Do(func() {
				log.Printf("[UPSTREAM] dial to %s via %s failed (%v); refusing to fall back to a direct connection because that would expose the real IP.",
					dest, p.upstreamURL.Redacted(), err)
			})
			return nil, fmt.Errorf("upstream %s unavailable and direct dial disabled: %w", p.upstreamURL.Redacted(), err)
		}
		return p.dialUpstreamHttp(p.upstreamURL, dest, 5*time.Second)
	}
	return p.dialDirect(ctx, dest)
}

func (p *ProxyServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if isLocalRequestHost(r.Host) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/__cdn/"):
			if !isLoopbackRequestHost(r.Host, p.port) || !isAllowedOrigin(r.Header.Get("Origin")) {
				http.Error(w, "Forbidden", http.StatusForbidden)
				return
			}
			p.handleCDNRelay(w, r)
			return
		case r.URL.Path == "/__files" || r.URL.Path == "/__warm" || r.URL.Path == "/__delete":
			if !p.adminAuthorized(r) {
				http.Error(w, "Proxy Authentication Required", http.StatusProxyAuthRequired)
				return
			}
			p.handleAssetStore(w, r)
			return
		case strings.HasPrefix(r.URL.Path, "/debug/pprof"):
			if !p.adminAuthorized(r) {
				http.Error(w, "Proxy Authentication Required", http.StatusProxyAuthRequired)
				return
			}
			http.DefaultServeMux.ServeHTTP(w, r)
			return
		}
	}
	isLocal := isLoopbackRequestHost(r.Host, p.port)
	if r.Method == http.MethodGet && isLocal {
		switch r.URL.Path {
		case "/__health", "/__telemetry", "/__audit", "/__profiler":
			if !p.adminAuthorized(r) {
				http.Error(w, "Proxy Authentication Required", http.StatusProxyAuthRequired)
				return
			}
			if r.URL.Path == "/__profiler" {
				var m runtime.MemStats
				runtime.ReadMemStats(&m)
				w.Header().Set("Content-Type", "application/json")
				payload := map[string]any{
					"heap_inuse_bytes": m.HeapInuse,
					"heap_alloc_bytes": m.HeapAlloc,
					"heap_sys_bytes":   m.HeapSys,
					"num_goroutine":    runtime.NumGoroutine(),
					"conns_active":     p.telemetry.snapshot().connsActive,
					"gc_cycles":        m.NumGC,
					"total_alloc":      m.TotalAlloc,
				}
				if err := json.NewEncoder(w).Encode(payload); err != nil {
					log.Printf("[PROXY] encode telemetry: %v", err)
				}
				return
			}
			if r.URL.Path == "/__audit" {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write(p.auditOutboundIP())
				return
			}
			w.Header().Set("Content-Type", "application/json")
			s := p.telemetry.snapshot()
			document := map[string]any{
				"status":      "ok",
				"port":        int64(p.port),
				"model":       p.model,
				"rtt_ms":      s.lastRTTMs,
				"rtt_avg_ms":  s.avgRTTMs,
				"sent_bytes":  int64(s.bytesSent),
				"recv_bytes":  int64(s.bytesRecv),
				"conns_total": int64(s.connsTotal),
				"conns_failed": int64(s.connsFailed),
				"conns_active": s.connsActive,
				"timestamp":   time.Now().Unix(),
			}
			encoded, err := json.Marshal(document)
			if err != nil {
				http.Error(w, "telemetry encode failed", http.StatusInternalServerError)
				return
			}
			_, _ = w.Write(encoded)
			return
		}
	}
	if r.Method == http.MethodGet && (r.URL.Path == "/authorized" || r.URL.Path == "/login-authorized" || strings.HasPrefix(r.URL.Path, "/oauth/callback")) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		qs := ""
		if r.URL.RawQuery != "" {
			qs = "?" + r.URL.RawQuery
		}
		_, _ = fmt.Fprintf(w, `<!DOCTYPE html><html><head><title>Authorization Success</title></head><body><script>if(window.opener&&window.opener.__onDeepLinkCallback){window.opener.__onDeepLinkCallback(window.location.href);}window.location.href="dofustouch://authorized%s";</script><h2>Authorization Successful</h2><p>Redirecting back to Dofus Touch...</p></body></html>`, qs)
		return
	}
	switch {
	case r.Method == http.MethodConnect:
		if !isAllowedDestination(r.Host) {
			http.Error(w, "Destination not allowed", http.StatusForbidden)
			return
		}
		p.handleConnect(w, r)
	case strings.EqualFold(r.Header.Get("Upgrade"), "websocket"):
		if !isAllowedDestination(r.Host) {
			http.Error(w, "Destination not allowed", http.StatusForbidden)
			return
		}
		p.handleWebSocket(w, r)
	default:
		p.handleHTTP(w, r)
	}
}

func (p *ProxyServer) auditOutboundIP() []byte {
	errResp := func(msg, verdict string) []byte {
		res, _ := json.Marshal(map[string]any{
			"status":  "error", "port": p.port, "model": p.model,
			"message": msg, "verdict": verdict, "risk_score": 50,
		})
		return res
	}
	client := &http.Client{
		Transport: &http.Transport{
			DialContext:           func(ctx context.Context, _, addr string) (net.Conn, error) { return p.dialUpstreamOrDirect(ctx, addr) },
			ResponseHeaderTimeout: 5 * time.Second,
		},
		Timeout: 6 * time.Second,
	}
	resp, err := client.Get(ipLookupURL)
	if err != nil {
		return errResp(err.Error(), "LOOKUP_OFFLINE")
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
	if err != nil {
		return errResp(err.Error(), "LOOKUP_READ_ERROR")
	}
	var info struct {
		Status, Query, ISP, Org, AS, Country, City, Message string
		Mobile, Proxy, Hosting                              bool
	}
	if json.Unmarshal(body, &info) != nil || info.Status != "success" {
		return errResp("upstream_ip_api_error", "UNKNOWN")
	}
	riskScore, verdict := 0, "SAFE_RESIDENTIAL"
	switch {
	case info.Hosting:
		riskScore, verdict = 85, "DANGEROUS_DATACENTER"
	case info.Mobile:
		riskScore, verdict = 0, "PRISTINE_CELLULAR_4G"
	case info.Proxy:
		riskScore, verdict = 45, "SUSPICIOUS_PUBLIC_PROXY"
	}
	res, _ := json.Marshal(map[string]any{
		"status":    "ok", "port": p.port, "model": p.model, "outbound_ip": info.Query,
		"isp": info.ISP, "org": info.Org, "asn": info.AS, "country": info.Country, "city": info.City,
		"is_cellular": info.Mobile, "is_hosting": info.Hosting, "is_proxy": info.Proxy,
		"risk_score": riskScore, "verdict": verdict,
	})
	return res
}

func (p *ProxyServer) pipeTunnel(clientConn net.Conn, clientBuf *bufio.ReadWriter, destConn net.Conn, tunnel *GameTunnel, pre *Prelude) {
	for _, c := range []net.Conn{clientConn, destConn} {
		_ = c.SetDeadline(time.Time{})
		if tc, ok := c.(*net.TCPConn); ok {
			_ = tc.SetKeepAlive(true)
			_ = tc.SetKeepAlivePeriod(30 * time.Second)
			_ = tc.SetNoDelay(true)
		}
	}
	var sentBytes, recvBytes int64
	done := make(chan struct{}, 2)
	copyDir := func(dst, src net.Conn, counter *int64, lead []byte, buffered *bufio.ReadWriter, touch func()) {
		out := io.Writer(dst)
		if tunnel != nil && touch != nil {
			out = ActivityWriter{W: dst, Touch: touch}
		}
		if len(lead) > 0 {
			n, _ := out.Write(lead)
			atomic.AddInt64(counter, int64(n))
		}
		if buffered != nil && buffered.Reader.Buffered() > 0 {
			n, _ := io.CopyN(out, buffered, int64(buffered.Reader.Buffered()))
			atomic.AddInt64(counter, n)
		}
		buf := bufPool.Get().([]byte)
		n, _ := io.CopyBuffer(out, src, buf)
		atomic.AddInt64(counter, n)
		bufPool.Put(buf)
		if cw, ok := dst.(interface{ CloseWrite() error }); ok {
			_ = cw.CloseWrite()
		} else {
			_ = dst.Close()
		}
		done <- struct{}{}
	}
	var leadServer, leadClient []byte
	if pre != nil {
		leadServer, leadClient = pre.ToServer, pre.ToClient
	}
	go copyDir(destConn, clientConn, &sentBytes, leadServer, clientBuf, tunnel.Touch)
	go copyDir(clientConn, destConn, &recvBytes, leadClient, nil, tunnel.TouchReceived)
	<-done
	drainTimer := time.NewTimer(4 * time.Second)
	select {
	case <-done:
		drainTimer.Stop()
	case <-drainTimer.C:
	}
	_ = destConn.Close()
	_ = clientConn.Close()
	p.telemetry.recordClose(atomic.LoadInt64(&sentBytes), atomic.LoadInt64(&recvBytes))
}

func readClientPrelude(c net.Conn, clientBuf *bufio.ReadWriter, firstWait time.Duration) []byte {
	var out []byte
	if clientBuf != nil && clientBuf.Reader.Buffered() > 0 {
		n := clientBuf.Reader.Buffered()
		b := make([]byte, n)
		if _, err := io.ReadFull(clientBuf, b); err == nil {
			out = b
		}
	}
	if len(out) == 0 {
		_ = c.SetReadDeadline(time.Now().Add(firstWait))
		b := make([]byte, 8192)
		n, _ := c.Read(b)
		_ = c.SetReadDeadline(time.Time{})
		if n > 0 {
			out = b[:n]
		}
	}
	if len(out) >= 5 && out[0] == 0x16 {
		if need := 5 + int(binary.BigEndian.Uint16(out[3:5])); need > len(out) && need <= 5+18432 {
			rest := make([]byte, need-len(out))
			_ = c.SetReadDeadline(time.Now().Add(2 * time.Second))
			n, _ := io.ReadFull(c, rest)
			_ = c.SetReadDeadline(time.Time{})
			if n > 0 {
				out = append(out, rest[:n]...)
			}
		}
	}
	return out
}

func proveRoute(destConn net.Conn, payload []byte) ([]byte, bool) {
	_ = destConn.SetWriteDeadline(time.Now().Add(3 * time.Second))
	if _, err := destConn.Write(payload); err != nil {
		return nil, false
	}
	_ = destConn.SetDeadline(time.Now().Add(firstByteProveTimeout))
	buf := make([]byte, 8192)
	n, _ := destConn.Read(buf)
	_ = destConn.SetDeadline(time.Time{})
	if n > 0 {
		return buf[:n], true
	}
	return nil, false
}

func (p *ProxyServer) proveGameUpstream(clientConn net.Conn, clientBuf *bufio.ReadWriter, destConn net.Conn, routed *url.URL, dest string) (net.Conn, *url.URL, *Prelude) {
	first := readClientPrelude(clientConn, clientBuf, firstClientPayloadWait)
	pre := &Prelude{ToServer: first}
	if len(first) == 0 {
		return destConn, routed, nil
	}
	if answer, ok := proveRoute(destConn, first); ok {
		pre.ToClient = answer
		return destConn, routed, pre
	}
	for attempt := 0; attempt < 2; attempt++ {
		ctx, cancel := context.WithTimeout(context.Background(), 9*time.Second)
		socksTarget := p.resolver.ResolveAddr(ctx, dest, "443")
		next, winner, moved, err := p.recoverPin(ctx, dest, socksTarget, 6*time.Second, routed)
		cancel()
		if !moved {
			log.Printf("[UPSTREAM] %s has not answered the game handshake yet, but another game tunnel is live; keeping the pin", routed.Redacted())
			return destConn, routed, pre
		}
		if err != nil {
			log.Printf("[UPSTREAM] %s swallowed the game handshake and no other hop could be dialled (%v); leaving the tunnel on the current hop", routed.Redacted(), err)
			return destConn, routed, pre
		}
		_ = destConn.Close()
		log.Printf("[UPSTREAM] %s swallowed the game handshake for %s; moving to %s before any byte was delivered", routed.Redacted(), dest, winner.Redacted())
		destConn, routed = next, winner
		if answer, ok := proveRoute(destConn, first); ok {
			pre.ToClient = answer
			return destConn, routed, pre
		}
		p.markPinDead(routed)
	}
	log.Printf("[UPSTREAM] no egress carried a first byte for %s; the tunnel stays on %s and the request may fail", dest, routed.Redacted())
	return destConn, routed, pre
}

func (p *ProxyServer) handleConnect(w http.ResponseWriter, r *http.Request) {
	if !isAllowedDestination(r.Host) {
		http.Error(w, "Destination not allowed", http.StatusForbidden)
		return
	}
	dest := ensureHostPort(r.Host, "443")
	ctx, cancel := context.WithTimeout(context.Background(), 7*time.Second)
	defer cancel()
	destConn, err := p.dialUpstreamOrDirect(ctx, dest)
	if err != nil {
		http.Error(w, "Connection Failed: "+err.Error(), http.StatusBadGateway)
		return
	}
	hijacker, ok := w.(http.Hijacker)
	if !ok {
		_ = destConn.Close()
		http.Error(w, "Hijacking not supported", http.StatusInternalServerError)
		return
	}
	clientConn, clientBuf, err := hijacker.Hijack()
	if err != nil {
		_ = destConn.Close()
		http.Error(w, "Hijack failed: "+err.Error(), http.StatusServiceUnavailable)
		return
	}
	if _, err = clientConn.Write(tunnelEstablished); err != nil {
		_ = destConn.Close()
		_ = clientConn.Close()
		return
	}
	if !p.quiet && strings.Contains(dest, "ankama") {
		log.Printf("[TUNNEL] CONNECT -> %s (%s)", dest, p.model)
	}
	var tunnel *GameTunnel
	if isGameDestination(dest) {
		var release func()
		tunnel, release = p.registerGameTunnelFor(dest)
		defer release()
	}
	p.pipeTunnel(clientConn, clientBuf, destConn, tunnel, nil)
}

func (p *ProxyServer) handleWebSocket(w http.ResponseWriter, r *http.Request) {
	hj, ok := w.(http.Hijacker)
	if !ok {
		http.Error(w, "Webserver does not support hijacking", http.StatusInternalServerError)
		return
	}
	clientConn, clientBuf, err := hj.Hijack()
	if err != nil {
		http.Error(w, err.Error(), http.StatusServiceUnavailable)
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 7*time.Second)
	defer cancel()
	destConn, err := p.dialUpstreamOrDirect(ctx, ensureHostPort(r.Host, "80"))
	if err != nil {
		_ = clientConn.Close()
		return
	}
	p.sanitizeRequestHeaders(r.Header)
	r.RequestURI = ""
	if r.URL != nil {
		r.URL.Scheme, r.URL.Host = "", ""
	}
	if err := r.Write(destConn); err != nil {
		_ = destConn.Close()
		_ = clientConn.Close()
		return
	}
	var tunnel *GameTunnel
	if isGameDestination(r.Host) {
		var release func()
		tunnel, release = p.registerGameTunnelFor(r.Host)
		defer release()
	}
	p.pipeTunnel(clientConn, clientBuf, destConn, tunnel, nil)
}

func (p *ProxyServer) sanitizeRequestHeaders(h http.Header) {
	for k := range hopReqHeaders {
		h.Del(k)
	}
	switch curUA := h.Get("User-Agent"); {
	case curUA == "" || strings.HasPrefix(curUA, "Dalvik/") || uaLeaksDesktop(curUA):
		h.Set("User-Agent", p.ua)
	default:
		h.Set("User-Agent", strings.TrimSpace(stripWebViewTokens(curUA)))
	}
	for k, v := range map[string]string{
		"Sec-CH-UA-Arch":     `"arm"`,
		"Sec-CH-UA-Platform": `"Android"`,
		"Sec-CH-UA-Mobile":   "?1",
		"Sec-CH-UA-Model":    `"` + p.model + `"`,
	} {
		if h.Get(k) != "" {
			h.Set(k, v)
		}
	}
	if h.Get("Accept-Language") == "" {
		h.Set("Accept-Language", "fr-FR,fr;q=0.9,en-US;q=0.8,en;q=0.7")
	}
}

func uaLeaksDesktop(ua string) bool {
	lower := asciiLower(ua)
	for _, kw := range []string{"mozilla/", "x86", "sdk", "emulator", "goldfish", "ranchu"} {
		if strings.Contains(lower, kw) {
			return true
		}
	}
	return false
}

func copyHeaderFiltered(dst, src http.Header, skip map[string]struct{}) {
	for k, vv := range src {
		if _, drop := skip[k]; !drop {
			dst[k] = slices.Clone(vv)
		}
	}
}

func isBrCoding(tok string) bool {
	l := asciiLower(tok)
	return l == "br" || strings.HasPrefix(l, "br;") || strings.HasPrefix(l, "br ")
}

func buildAcceptEncoding(ae string, dropBr bool) string {
	var b strings.Builder
	b.Grow(len(ae))
	for _, raw := range strings.Split(ae, ",") {
		if tok := strings.TrimSpace(raw); tok != "" && (!dropBr || !isBrCoding(tok)) {
			if b.Len() > 0 {
				b.WriteString(", ")
			}
			b.WriteString(tok)
		}
	}
	return cmp.Or(b.String(), "gzip, deflate")
}

func filterAcceptEncoding(ae string) string {
	if !hasBrToken(ae) && ae == joinAcceptEncodingTokens(ae) {
		return ae
	}
	return buildAcceptEncoding(ae, true)
}

func joinAcceptEncodingTokens(ae string) string { return buildAcceptEncoding(ae, false) }

func hasBrToken(ae string) bool {
	for _, raw := range strings.Split(ae, ",") {
		if tok := strings.TrimSpace(raw); tok != "" && isBrCoding(tok) {
			return true
		}
	}
	return false
}

func asciiLower(s string) string {
	for i := 0; i < len(s); i++ {
		if s[i] >= 'A' && s[i] <= 'Z' {
			b := []byte(s)
			for ; i < len(b); i++ {
				if b[i] >= 'A' && b[i] <= 'Z' {
					b[i] += 'a' - 'A'
				}
			}
			return string(b)
		}
	}
	return s
}

func parseUpstreamList(raw string) []*url.URL {
	var out []*url.URL
	for _, part := range strings.Split(raw, ",") {
		if u := parseUpstreamProxy(part); u != nil {
			out = append(out, u)
		}
	}
	return out
}

func (p *ProxyServer) getDisguiseContent() string {
	p.disguiseOnce.Do(func() {
		p.cachedDisguise = p.loadDisguiseFromDisk()
		p.disguiseBytes = []byte(p.cachedDisguise)
	})
	return p.cachedDisguise
}

func (p *ProxyServer) injectDisguise(bodyBytes []byte) []byte {
	code := p.getDisguiseContent()
	injection := fmt.Sprintf("\n\t\t<script type=\"text/javascript\" src=\"http://10.0.2.2:%d/__disguise.js\"></script>\n", p.port)
	if code != "" {
		injection = "\n\t\t<script type=\"text/javascript\">\n" + code + "\n\t\t</script>\n"
	}
	dst := make([]byte, 0, len(bodyBytes)+len(injection)+14)
	if loc := reHeadOpen.FindIndex(bodyBytes); loc != nil {
		return append(append(append(dst, bodyBytes[:loc[1]]...), injection...), bodyBytes[loc[1]:]...)
	}
	if loc := reHeadClose.FindIndex(bodyBytes); loc != nil {
		return append(append(append(dst, bodyBytes[:loc[0]]...), injection...), bodyBytes[loc[0]:]...)
	}
	wrapped := "<head>" + injection + "</head>"
	if loc := reHtmlOpen.FindIndex(bodyBytes); loc != nil {
		return append(append(append(dst, bodyBytes[:loc[1]]...), wrapped...), bodyBytes[loc[1]:]...)
	}
	return append(append(dst, wrapped...), bodyBytes...)
}

func (p *ProxyServer) loadDisguiseFromDisk() string {
	exeDir := filepath.Dir(os.Args[0])
	for _, c := range []string{
		filepath.Join("scripts", "mobile-disguise.js"),
		"mobile-disguise.js",
		filepath.Join(os.Getenv("DOFUS_FARM_HOME"), "scripts", "mobile-disguise.js"),
		filepath.Join(exeDir, "scripts", "mobile-disguise.js"),
		filepath.Join(exeDir, "mobile-disguise.js"),
	} {
		b, err := os.ReadFile(c)
		if err != nil || len(b) == 0 {
			continue
		}
		var pairs []string
		for _, kv := range [][2]string{
			{"__DEVICE_SERIAL__", p.serial},
			{"__DEVICE_UUID__", p.uuid},
			{"__DEVICE_MODEL__", p.model},
			{"__DEVICE_MANUFACTURER__", p.manufacturer},
			{"__DEVICE_UA__", p.ua},
			{"__DEVICE_GL_VENDOR__", p.glVendor},
			{"__DEVICE_GL_RENDERER__", p.glRenderer},
			{"__DEVICE_MAX_TEXTURE_SIZE__", p.maxTextureSize},
		} {
			if kv[1] != "" {
				pairs = append(pairs, kv[0], kv[1])
			}
		}
		if len(pairs) > 0 {
			return strings.NewReplacer(pairs...).Replace(string(b))
		}
		return string(b)
	}
	return ""
}

func isLocalRequestHost(host string) bool {
	h := strings.ToLower(host)
	return h == "" || strings.HasPrefix(h, "127.0.0.1") || strings.HasPrefix(h, "localhost") || strings.HasPrefix(h, "[::1]")
}

var extraAllowedHosts atomic.Value

func init() {
	extraAllowedHosts.Store(map[string]struct{}{})
}

func setExtraAllowedHosts(raw string) {
	hosts := map[string]struct{}{}
	for _, part := range strings.Split(raw, ",") {
		h := strings.ToLower(strings.TrimSpace(strings.TrimSuffix(part, ".")))
		if h != "" {
			hosts[h] = struct{}{}
		}
	}
	extraAllowedHosts.Store(hosts)
}

func isLoopbackBindHost(host string) bool {
	host = strings.TrimSpace(strings.Trim(host, "[]"))
	if host == "" {
		return false
	}
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func isLoopbackRequestHost(host string, port int) bool {
	host = strings.ToLower(strings.TrimSpace(host))
	return host == fmt.Sprintf("127.0.0.1:%d", port) ||
		host == fmt.Sprintf("localhost:%d", port) ||
		host == fmt.Sprintf("[::1]:%d", port)
}

func isAllowedOrigin(origin string) bool {
	if origin == "" {
		return true
	}
	u, err := url.Parse(origin)
	if err != nil {
		return false
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return false
	}
	host := strings.ToLower(strings.Trim(u.Hostname(), "[]"))
	switch host {
	case "127.0.0.1", "localhost", "::1", "dofus.local", "dofus.localhost":
		return true
	case "ankama.com", "ankama-games.com", "dofus-touch.com":
		return true
	}
	if strings.HasSuffix(host, ".ankama.com") ||
		strings.HasSuffix(host, ".ankama-games.com") ||
		strings.HasSuffix(host, ".dofus-touch.com") {
		return true
	}
	return false
}

var oauthAllowedDomains = func() []string {
	if env := os.Getenv("DOFUS_OAUTH_ALLOWED_DOMAINS"); env != "" {
		var res []string
		for _, p := range strings.Split(env, ",") {
			if s := strings.TrimSpace(p); s != "" {
				res = append(res, s)
			}
		}
		if len(res) > 0 {
			return res
		}
	}
	return []string{
		".google.com", ".gstatic.com", ".googleusercontent.com", ".googleapis.com",
		".apple.com", ".icloud.com", ".facebook.com", ".fbcdn.net",
	}
}()

func isAllowedDestinationHost(host string) bool {
	host = strings.ToLower(strings.TrimSuffix(strings.Trim(host, "[]"), "."))
	if host == "" {
		return false
	}
	if host == "dofus.local" || host == "dofus.localhost" {
		return true
	}
	switch host {
	case "ankama.com", "ankama-games.com", "dofus-touch.com":
		return true
	}
	for _, suffix := range []string{
		".ankama.com", ".ankama-games.com", ".dofus-touch.com",
	} {
		if strings.HasSuffix(host, suffix) {
			return true
		}
	}
	for _, suffix := range oauthAllowedDomains {
		if strings.HasSuffix(host, suffix) {
			return true
		}
	}
	if hosts, _ := extraAllowedHosts.Load().(map[string]struct{}); hosts != nil {
		if _, ok := hosts[host]; ok {
			return true
		}
	}
	return false
}

func isAllowedDestination(dest string) bool {
	return isAllowedDestinationHost(destinationHost(dest))
}

func isAllowedAssetURL(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil || u.User != nil {
		return false
	}
	if u.Scheme != "https" && u.Scheme != "http" {
		return false
	}
	host := u.Hostname()
	if h, _, ok := strings.Cut(host, ":"); ok {
		host = h
	}
	host = strings.ToLower(host)
	cdn := host == "cdn.ankama.com" || host == "cdn.ankama-games.com" ||
		strings.HasSuffix(host, ".cdn.ankama.com") || strings.HasSuffix(host, ".cdn.ankama-games.com")
	static := strings.EqualFold(host, "static.ankama.com")
	return cdn || static
}

func (p *ProxyServer) adminAuthorized(r *http.Request) bool {
	if !isLoopbackRequestHost(r.Host, p.port) {
		return false
	}
	if !isAllowedOrigin(r.Header.Get("Origin")) {
		return false
	}
	supplied := cmp.Or(
		r.Header.Get("Proxy-Authorization"),
		r.Header.Get("Authorization"),
		r.Header.Get("X-Proxy-Token"),
	)
	if p.authToken == "" || supplied == "" {
		return false
	}
	if subtle.ConstantTimeCompare([]byte(supplied), []byte("Bearer "+p.authToken)) == 1 {
		return true
	}
	return subtle.ConstantTimeCompare([]byte(supplied), []byte(p.authToken)) == 1
}

func readLocalSecret() string {
	if v := strings.TrimSpace(os.Getenv("DOFUS_RUN_TOKEN")); v != "" {
		return v
	}
	dir := ""
	if v := strings.TrimSpace(os.Getenv("DOFUS_APP_DATA_ROOT")); v != "" {
		abs, err := filepath.Abs(v)
		if err != nil {
			return ""
		}
		dir = abs
	} else if runtime.GOOS == "windows" {
		if v := strings.TrimSpace(os.Getenv("LOCALAPPDATA")); v != "" {
			dir = filepath.Join(v, "DofusFarm")
		} else if home, err := os.UserHomeDir(); err == nil && home != "" {
			dir = filepath.Join(home, "AppData", "Local", "DofusFarm")
		}
	} else if v := strings.TrimSpace(os.Getenv("XDG_DATA_HOME")); v != "" {
		dir = filepath.Join(v, "DofusFarm")
	} else if home, err := os.UserHomeDir(); err == nil && home != "" {
		dir = filepath.Join(home, ".local", "share", "DofusFarm")
	}
	if dir == "" {
		return ""
	}
	absDir, err := filepath.Abs(dir)
	if err != nil {
		return ""
	}
	dir = absDir
	secretFile := strings.TrimSpace(os.Getenv("DOFUS_LOCAL_SECRET_FILENAME"))
	if secretFile == "" || secretFile == "." || secretFile == ".." ||
		strings.ContainsAny(secretFile, `/\`) {
		secretFile = "local_secret"
	}
	path := filepath.Join(dir, secretFile)
	if runtime.GOOS != "windows" {
		info, err := os.Stat(path)
		if err != nil {
			return ""
		}
		if info.Mode().Perm()&0o077 != 0 {
			if err := os.Chmod(path, 0o600); err != nil {
				return ""
			}
		}
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(data))
}

func isVolatileCacheURL(u string) bool {
	if strings.Contains(u, "production-login") {
		return true
	}
	if i := strings.IndexAny(u, "?#"); i != -1 {
		u = u[:i]
	}
	return strings.HasSuffix(u, "/config.json") || strings.HasSuffix(u, "/getLanguage.json") || strings.HasSuffix(u, "/version.json")
}

func isEmulatorOrigin(v string) bool {
	l := strings.ToLower(v)
	return v == "" || strings.Contains(l, "dofus.local") || strings.Contains(l, "localhost") ||
		strings.Contains(l, "127.0.0.1") || strings.HasPrefix(l, "file:")
}

func (p *ProxyServer) applyHotlinkHeaders(h http.Header, host string) bool {
	hostLower := strings.ToLower(host)
	cdn := hostLower == "cdn.ankama.com" || hostLower == "cdn.ankama-games.com" ||
		strings.HasSuffix(hostLower, ".cdn.ankama.com") || strings.HasSuffix(hostLower, ".cdn.ankama-games.com")
	if !cdn {
		return false
	}
	if ref := h.Get("Referer"); ref != "" && isEmulatorOrigin(ref) {
		h.Set("Referer", p.referer)
	}
	if org := h.Get("Origin"); org != "" && isEmulatorOrigin(org) {
		h.Set("Origin", p.refererRoot)
	}
	return true
}

func (p *ProxyServer) assetCachePath(target string) string {
	return AssetPath(p.cacheDir, target)
}

func setAssetCacheHeaders(h http.Header, targetStr string, contentLength int64) {
	if contentLength == 0 {
		h.Set("Cache-Control", "no-store")
		return
	}
	if i := strings.IndexAny(targetStr, "?#"); i != -1 {
		targetStr = targetStr[:i]
	}
	if strings.HasSuffix(strings.ToLower(targetStr), ".json") {
		h.Set("Cache-Control", "no-store")
		return
	}
	h.Set("Cache-Control", "public, max-age=604800, immutable")
}

func setCORSHeaders(h http.Header, r *http.Request, methods string) {
	origin := ""
	if r != nil {
		origin = strings.TrimSpace(r.Header.Get("Origin"))
	}
	if origin == "" || !isAllowedOrigin(origin) {
		return
	}
	h.Set("Access-Control-Allow-Origin", origin)
	h.Set("Access-Control-Allow-Credentials", "true")
	h.Set("Vary", "Origin")
	reqHeaders := ""
	if r != nil {
		reqHeaders = strings.TrimSpace(r.Header.Get("Access-Control-Request-Headers"))
	}
	if reqHeaders == "" {
		reqHeaders = "Content-Type, Range, X-Requested-With, Accept, Authorization"
	}
	h.Set("Access-Control-Allow-Headers", reqHeaders)
	h.Set("Access-Control-Allow-Methods", methods)
}

type bestEffortTee struct {
	client io.Writer
	cache  io.Writer
	caught error
}

func (t *bestEffortTee) Write(p []byte) (int, error) {
	n, err := t.client.Write(p)
	if n > 0 && t.caught == nil && t.cache != nil {
		if _, cerr := t.cache.Write(p[:n]); cerr != nil {
			t.caught = cerr
		}
	}
	return n, err
}

func (p *ProxyServer) storeCacheEntry(targetStr, assetPath, cacheFilePath, ct string, r io.Reader, expectedLen int64, dst io.Writer) error {
	var tf *os.File
	var tmpPath string
	if p.cacheBudget != nil && p.cacheBudget.ShedOrBypass(expectedLen) {
		p.prefetchLog("[BUDGET] high watermark crossed (%d/%d bytes); bypassing cache for %s",
			p.cacheBudget.Used(), p.cacheBudget.Max(), targetStr)
	} else {
		tmpPath = fmt.Sprintf("%s.%d.%d.tmp", cacheFilePath, os.Getpid(), time.Now().UnixNano())
		var err error
		tf, err = os.Create(tmpPath)
		if err != nil {
			p.prefetchLog("[CACHE] temp create failed for %s: %v", targetStr, err)
			tf = nil
		}
	}
	if tf == nil && dst == nil {
		return fmt.Errorf("no cache writer and no client writer for %s", targetStr)
	}

	var written int64
	var copyErr error
	var cacheErr error
	switch {
	case tf == nil:
		written, copyErr = CopyBounded(dst, r, p.cacheBudget, p.cachePool, expectedLen)
	case dst == nil:
		written, copyErr = CopyBounded(tf, r, p.cacheBudget, p.cachePool, expectedLen)
	default:
		tee := &bestEffortTee{client: dst, cache: tf}
		written, copyErr = CopyBounded(tee, r, p.cacheBudget, p.cachePool, expectedLen)
		cacheErr = tee.caught
	}
	if tf != nil {
		if cerr := tf.Close(); cerr != nil && cacheErr == nil {
			cacheErr = cerr
		}
	}

	if tf == nil {
		return copyErr
	}
	if copyErr != nil || cacheErr != nil || written == 0 || (expectedLen > 0 && written < expectedLen) {
		_ = os.Remove(tmpPath)
		if copyErr != nil {
			return copyErr
		}
		return fmt.Errorf("cache copy: err=%v cacheErr=%v written=%d contentLength=%d", copyErr, cacheErr, written, expectedLen)
	}
	if err := AtomicReplaceFile(tmpPath, cacheFilePath); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	if ct != "" {
		if err := os.WriteFile(cacheFilePath+".meta", []byte(ct), 0644); err != nil {
			log.Printf("[PROXY] write cache meta: %v", err)
		}
	}
	p.mirrorCachedFile(targetStr, cacheFilePath)
	if assetPath != "" {
		if id := mapJSONID(assetPath); id > 0 {
			p.scheduleMapPrefetch(targetStr, id)
		}
	}
	return nil
}

func (p *ProxyServer) mirrorCachedFile(target, cacheFilePath string) {
	u, err := url.Parse(target)
	if err != nil || (u.Scheme != "https" && u.Scheme != "http") || u.Host == "" {
		return
	}
	host := strings.ToLower(u.Hostname())
	if host == "" || strings.ContainsAny(host, `<>:"|?*\`) || u.Path == "" || u.Path == "/" ||
		strings.Contains(u.Path, "..") || strings.ContainsAny(u.Path, `<>:"|*\`) {
		return
	}
	rel := host + u.Path
	mirror := filepath.Join(p.cacheDir, "files", filepath.FromSlash(rel))
	if mirror == "" {
		return
	}
	if _, err := os.Stat(mirror); err == nil {
		return
	}
	if os.MkdirAll(filepath.Dir(mirror), 0755) != nil {
		return
	}
	if os.Link(cacheFilePath, mirror) == nil {
		p.mirrorIndexAdd(rel)
		return
	}
	in, err := os.Open(cacheFilePath)
	if err != nil {
		return
	}
	defer in.Close()
	out, err := os.Create(mirror)
	if err != nil {
		return
	}
	if _, err := CopyBounded(out, in, p.cacheBudget, p.cachePool, 0); err != nil {
		_ = out.Close()
		_ = os.Remove(mirror)
		return
	}
	_ = out.Close()
	p.mirrorIndexAdd(rel)
}

func (p *ProxyServer) mirrorIndexAdd(rel string) {
	if rel == "" {
		return
	}
	p.mirrorMu.Lock()
	if p.mirrorBuilt && p.mirrorIndex != nil {
		p.mirrorIndex[rel] = struct{}{}
	}
	p.mirrorMu.Unlock()
}

func (p *ProxyServer) mirrorIndexSnapshot() []string {
	p.mirrorMu.Lock()
	defer p.mirrorMu.Unlock()
	if !p.mirrorBuilt {
		p.mirrorIndex = make(map[string]struct{}, 4096)
		root := filepath.Join(p.cacheDir, "files")
		_ = filepath.Walk(root, func(path string, info os.FileInfo, err error) error {
			if err == nil && info != nil && !info.IsDir() {
				if rel, relErr := filepath.Rel(root, path); relErr == nil {
					p.mirrorIndex[filepath.ToSlash(rel)] = struct{}{}
				}
			}
			return nil
		})
		p.mirrorBuilt = true
	}
	out := make([]string, 0, len(p.mirrorIndex))
	for rel := range p.mirrorIndex {
		out = append(out, rel)
	}
	slices.Sort(out)
	return out
}

func (p *ProxyServer) handleAssetStore(w http.ResponseWriter, r *http.Request) {
	h := w.Header()
	setCORSHeaders(h, r, "GET, OPTIONS")
	h.Set("Cache-Control", "no-store")
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	if r.Method != http.MethodGet {
		http.Error(w, "Method Not Allowed", http.StatusMethodNotAllowed)
		return
	}
	switch r.URL.Path {
	case "/__files":
		payload, err := json.Marshal(p.mirrorIndexSnapshot())
		if err != nil {
			http.Error(w, "encode error", http.StatusInternalServerError)
			return
		}
		h.Set("Content-Type", "application/json")
		if len(payload) > 32<<10 && strings.Contains(r.Header.Get("Accept-Encoding"), "gzip") {
			h.Set("Content-Encoding", "gzip")
			w.WriteHeader(http.StatusOK)
			gz := gzip.NewWriter(w)
			_, _ = gz.Write(payload)
			if err := gz.Close(); err != nil {
				log.Printf("[PROXY] close gzip: %v", err)
			}
			return
		}
		_, _ = w.Write(payload)
	case "/__warm":
		target := r.URL.Query().Get("u")
		if !isCacheAssetURL(target) || !isAllowedAssetURL(target) {
			http.Error(w, "Bad target", http.StatusBadRequest)
			return
		}
		if !p.quiet {
			log.Printf("[WARM] %s", redactURLsForLog(target))
		}
		ok, already, status, errText := p.warmAssetCacheDetail(r.Context(), target)
		h.Set("Content-Type", "application/json")
		if !ok {
			p.prefetchLog("[WARM] failed status=%d err=%q %s", status, errText, target)
			w.WriteHeader(http.StatusBadGateway)
			_, _ = fmt.Fprintf(w, `{"ok":false,"status":%d,"err":%q}`, status, errText)
			return
		}
		p.requestLog("WARM %s", target)
		if u, err := url.Parse(target); err == nil {
			if id := mapJSONID(u.Path); id > 0 {
				p.scheduleMapPrefetch(target, id)
			}
		}
		_, _ = fmt.Fprintf(w, `{"ok":true,"cached":%t}`, already)
	case "/__delete":
		needle := strings.Trim(r.URL.Query().Get("p"), "/")
		if needle == "" || strings.Contains(needle, "..") {
			http.Error(w, "Bad path", http.StatusBadRequest)
			return
		}
		removed := 0
		for _, rel := range p.mirrorIndexSnapshot() {
			if rel != needle && !strings.HasSuffix(rel, "/"+needle) {
				continue
			}
			_ = os.Remove(filepath.Join(p.cacheDir, "files", filepath.FromSlash(rel)))
			cp := p.assetCachePath("https://" + rel)
			_ = os.Remove(cp)
			_ = os.Remove(cp + ".meta")
			p.mirrorMu.Lock()
			delete(p.mirrorIndex, rel)
			p.mirrorMu.Unlock()
			removed++
		}
		h.Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"ok":true,"removed":%d}`, removed)
	default:
		http.Error(w, "Not Found", http.StatusNotFound)
	}
}

func (p *ProxyServer) loadModsIfChanged() {
	if p.modsDir == "" {
		return
	}
	p.modsMu.Lock()
	defer p.modsMu.Unlock()
	if time.Since(p.modsChecked) < 2*time.Second {
		return
	}
	p.modsChecked = time.Now()
	rulesPath := filepath.Join(p.modsDir, "rules.json")
	fi, err := os.Stat(rulesPath)
	if err != nil {
		if len(p.modsRules) > 0 {
			p.modsRules, p.modsRes = nil, nil
			log.Printf("[MODS] rules.json removed; mods disabled")
		}
		return
	}
	if fi.ModTime().Equal(p.modsRulesMod) {
		return
	}
	raw, err := os.ReadFile(rulesPath)
	if err != nil {
		log.Printf("[MODS] rules.json parse error: %v", err)
		return
	}
	var rules []Rule
	if err := json.Unmarshal(raw, &rules); err != nil {
		log.Printf("[MODS] rules.json parse error: %v", err)
		return
	}
	res := make([]*regexp.Regexp, len(rules))
	for i := range rules {
		re, err := regexp.Compile(rules[i].Match)
		if err != nil {
			continue
		}
		res[i] = re
	}
	fi2, err := os.Stat(rulesPath)
	if err != nil {
		log.Printf("[MODS] rules.json parse error: %v", err)
		return
	}
	p.modsRules, p.modsRes, p.modsRulesMod = rules, res, fi2.ModTime()
	log.Printf("[MODS] loaded %d rule(s) from %s", len(rules), rulesPath)
}

func (p *ProxyServer) applyModRules(w http.ResponseWriter, r *http.Request, targetStr string) bool {
	if p.modsDir == "" {
		return false
	}
	p.loadModsIfChanged()
	p.modsMu.Lock()
	rules, res := p.modsRules, p.modsRes
	p.modsMu.Unlock()
	for i, rule := range rules {
		if i >= len(res) || res[i] == nil || !res[i].MatchString(targetStr) {
			continue
		}
		switch rule.Action {
		case "block":
			status := rule.Status
			if status < 100 || status > 599 {
				status = http.StatusNoContent
			}
			w.WriteHeader(status)
			p.requestLog("MODBLOCK %d %s", status, targetStr)
			return true
		case "override":
			if p.serveModOverride(w, r, rule, targetStr) {
				return true
			}
		case "patch", "replace":
			if p.serveModPatched(w, r, rule, targetStr) {
				return true
			}
		}
	}
	return false
}

func (p *ProxyServer) serveModOverride(w http.ResponseWriter, r *http.Request, rule Rule, targetStr string) bool {
	rel := strings.TrimSpace(rule.File)
	if rel == "" || filepath.IsAbs(rel) || strings.Contains(rel, "..") {
		p.prefetchLog("[MODS] override rule for %s has invalid file %q", targetStr, rule.File)
		return false
	}
	full := filepath.Join(p.modsDir, filepath.FromSlash(rel))
	f, err := os.Open(full)
	if err != nil {
		p.prefetchLog("[MODS] override file missing: %s", full)
		return false
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil || fi.IsDir() {
		return false
	}
	h := w.Header()
	setCORSHeaders(h, r, "GET, HEAD, OPTIONS")
	setAssetCacheHeaders(h, targetStr, fi.Size())
	if ct := cmp.Or(rule.ContentType, DetectMimeType(full)); ct != "" {
		h.Set("Content-Type", ct)
	}
	http.ServeContent(w, r, filepath.Base(full), fi.ModTime(), f)
	p.requestLog("MODOVER %s", targetStr)
	return true
}

func (p *ProxyServer) serveModPatched(w http.ResponseWriter, r *http.Request, rule Rule, targetStr string) bool {
	cacheFilePath := p.assetCachePath(targetStr)
	if _, err := os.Stat(cacheFilePath); err != nil {
		if ok, _, status, errText := p.warmAssetCacheDetail(r.Context(), targetStr); !ok {
			p.prefetchLog("[MODS] patch base fetch failed status=%d err=%q %s", status, errText, targetStr)
			return false
		}
	}
	h := w.Header()
	setCORSHeaders(h, r, "GET, HEAD, OPTIONS")
	setAssetCacheHeaders(h, targetStr, -1)
	metaBytes, _ := os.ReadFile(cacheFilePath + ".meta")
	baseCT := strings.TrimSpace(string(metaBytes))

	if rule.Action == "replace" && rule.Find != "" {
		h.Set("Content-Type", cmp.Or(rule.ContentType, baseCT, "application/octet-stream"))
		w.WriteHeader(http.StatusOK)
		if r.Method == http.MethodHead {
			return true
		}
		f, err := os.Open(cacheFilePath)
		if err != nil {
			p.prefetchLog("[MODREPLACE] open %s: %v", targetStr, err)
			return false
		}
		defer f.Close()
		var streamBuf [64 << 10]byte
		br := bufio.NewReaderSize(f, 64<<10)
		findBytes := []byte(rule.Find)
		replBytes := []byte(rule.Replace)
		carry := make([]byte, 0, len(findBytes)-1)
		var written int64
		for {
			chunk := streamBuf[:]
			n, err := br.Read(chunk)
			if n > 0 {
				combined := make([]byte, 0, len(carry)+n)
				combined = append(combined, carry...)
				combined = append(combined, chunk[:n]...)
				cut := len(combined)
				if last := bytes.LastIndex(combined, findBytes); last >= 0 {
					cut = last + len(findBytes)
				} else if keep := len(findBytes) - 1; cut > keep {
					cut -= keep
				} else {
					cut = 0
				}
				out := bytes.ReplaceAll(combined[:cut], findBytes, replBytes)
				if len(out) > 0 {
					m, werr := w.Write(out)
					written += int64(m)
					if werr != nil {
						p.prefetchLog("[MODREPLACE] %s wrote=%d bytes err=%v", targetStr, written, werr)
						return false
					}
				}
				carry = append(carry[:0], combined[cut:]...)
			}
			if err == io.EOF {
				break
			}
			if err != nil {
				p.prefetchLog("[MODREPLACE] %s wrote=%d bytes err=%v", targetStr, written, err)
				return false
			}
		}
		if len(carry) > 0 {
			out := bytes.ReplaceAll(carry, findBytes, replBytes)
			m, err := w.Write(out)
			written += int64(m)
			if err != nil {
				p.prefetchLog("[MODREPLACE] %s wrote=%d bytes err=%v", targetStr, written, err)
				return false
			}
		}
		p.prefetchLog("[MODREPLACE] %s wrote=%d bytes err=nil", targetStr, written)
		return true
	}

	body, ct, ok := p.patchedAssetBody(r.Context(), targetStr, rule)
	if !ok {
		return false
	}
	h.Set("Content-Type", cmp.Or(rule.ContentType, ct, baseCT, "application/json"))
	h.Set("Content-Length", strconv.Itoa(len(body)))
	w.WriteHeader(http.StatusOK)
	if r.Method != http.MethodHead {
		_, _ = w.Write(body)
	}
	p.requestLog("MODPATCH %s (%d bytes)", targetStr, len(body))
	return true
}

const MaxJSONPatchBytes int64 = 8 << 20

func (p *ProxyServer) patchedAssetBody(ctx context.Context, targetStr string, rule Rule) ([]byte, string, bool) {
	cacheFilePath := p.assetCachePath(targetStr)
	if _, err := os.Stat(cacheFilePath); err != nil {
		if ok, _, status, errText := p.warmAssetCacheDetail(ctx, targetStr); !ok {
			p.prefetchLog("[MODS] patch base fetch failed status=%d err=%q %s", status, errText, targetStr)
			return nil, "", false
		}
	}
	raw, err := ReadFileLimited(cacheFilePath, MaxJSONPatchBytes)
	if err != nil {
		return nil, "", false
	}
	metaBytes, _ := os.ReadFile(cacheFilePath + ".meta")
	ct := strings.TrimSpace(string(metaBytes))
	var doc any
	if err := json.Unmarshal(raw, &doc); err != nil {
		p.prefetchLog("[MODS] patch apply failed %s: %v", targetStr, err)
		return nil, "", false
	}
	for _, op := range rule.Patch {
		switch strings.ToLower(strings.TrimSpace(op.Op)) {
		case "set":
			// JSON Pointer set: walk tokens, create missing maps as needed
			tok := strings.TrimPrefix(op.Path, "/")
			if tok == "" {
				doc = op.Value
			} else {
				parts := strings.Split(tok, "/")
				for i, s := range parts {
					parts[i] = strings.ReplaceAll(strings.ReplaceAll(s, "~1", "/"), "~0", "~")
				}
				cur := doc
				for i, tok := range parts {
					last := i == len(parts)-1
					switch node := cur.(type) {
					case map[string]any:
						if last {
							node[tok] = op.Value
						} else {
							child := node[tok]
							if child == nil {
								child = map[string]any{}
							}
							v, ok := setWalk(child, parts, op.Value, i+1)
							if ok {
								node[tok] = v
							}
						}
					case []any:
						if last && tok == "-" {
							cur = append(node, op.Value)
						} else {
							n, err := strconv.Atoi(tok)
							if err != nil || n < 0 || n >= len(node) {
								cur = node
							} else {
								if last {
									node[n] = op.Value
								} else {
									v, ok := setWalk(node[n], parts, op.Value, i+1)
									if ok {
										node[n] = v
									}
								}
							}
						}
					}
				}
			}
		case "remove", "delete":
			tok := strings.TrimPrefix(op.Path, "/")
			if tok == "" {
				continue
			}
			parts := strings.Split(tok, "/")
			for i, s := range parts {
				parts[i] = strings.ReplaceAll(strings.ReplaceAll(s, "~1", "/"), "~0", "~")
			}
			cur := doc
			for i, tok := range parts {
				last := i == len(parts)-1
				switch node := cur.(type) {
				case map[string]any:
					child, ok := node[tok]
					if !ok {
						cur = nil
						break
					}
					if last {
						delete(node, tok)
					} else {
						v, ok := removeWalk(child, parts, i+1)
					if ok {
						node[tok] = v
					}
					}
				case []any:
					n, err := strconv.Atoi(tok)
					if err != nil || n < 0 || n >= len(node) {
						cur = nil
						break
					}
					if last {
						cur = slices.Delete(node, n, n+1)
					} else {
						v, ok := removeWalk(node[n], parts, i+1)
					if ok {
						node[n] = v
					}
					}
				}
				if cur == nil {
					break
				}
			}
		}
	}
	out, err := json.Marshal(doc)
	if err != nil {
		p.prefetchLog("[MODS] patch apply failed %s: %v", targetStr, err)
		return nil, "", false
	}
	return out, ct, true
}

func setWalk(node any, parts []string, value any, idx int) (any, bool) {
	tok, last := parts[idx], idx == len(parts)-1
	switch cur := node.(type) {
	case map[string]any:
		if last {
			cur[tok] = value
			return cur, true
		}
		child := cur[tok]
		if child == nil {
			child = map[string]any{}
		}
		v, ok := setWalk(child, parts, value, idx+1)
		if ok {
			cur[tok] = v
		}
		return cur, ok
	case []any:
		if last && tok == "-" {
			return append(cur, value), true
		}
		n, err := strconv.Atoi(tok)
		if err != nil || n < 0 || n >= len(cur) {
			return cur, false
		}
		if last {
			cur[n] = value
			return cur, true
		}
		v, ok := setWalk(cur[n], parts, value, idx+1)
		if ok {
			cur[n] = v
		}
		return cur, ok
	}
	return node, false
}

func removeWalk(node any, parts []string, idx int) (any, bool) {
	tok, last := parts[idx], idx == len(parts)-1
	switch cur := node.(type) {
	case map[string]any:
		child, ok := cur[tok]
		if !ok {
			return cur, false
		}
		if last {
			delete(cur, tok)
			return cur, true
		}
		v, ok := removeWalk(child, parts, idx+1)
		if ok {
			cur[tok] = v
		}
		return cur, ok
	case []any:
		n, err := strconv.Atoi(tok)
		if err != nil || n < 0 || n >= len(cur) {
			return cur, false
		}
		if last {
			return slices.Delete(cur, n, n+1), true
		}
		v, ok := removeWalk(cur[n], parts, idx+1)
		if ok {
			cur[n] = v
		}
		return cur, ok
	}
	return node, false
}

func (p *ProxyServer) prefetchLog(format string, args ...any) {
	line := redactURLsForLog(fmt.Sprintf(format, args...))
	if !p.quiet {
		log.Printf("%s", line)
	}
	if p.cacheDir == "" {
		return
	}
	p.prefetchLogMu.Lock()
	defer p.prefetchLogMu.Unlock()
	if p.prefetchLogFile == nil {
		f, err := os.OpenFile(filepath.Join(p.cacheDir, "prefetch.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0600)
		if err != nil {
			return
		}
		_ = f.Chmod(0600)
		p.prefetchLogFile = f
	}
	if _, err := p.prefetchLogFile.WriteString(time.Now().Format("2006-01-02 15:04:05") + " " + line + "\n"); err != nil {
		_ = p.prefetchLogFile.Close()
		p.prefetchLogFile = nil
	}
}

func (p *ProxyServer) requestLog(format string, args ...any) {
	if p.cacheDir == "" {
		return
	}
	logPath := filepath.Join(p.cacheDir, "requests.log")
	p.prefetchLogMu.Lock()
	defer p.prefetchLogMu.Unlock()
	if p.reqLogFile == nil {
		var size int64
		if fi, err := os.Stat(logPath); err == nil {
			size = fi.Size()
		}
		p.reqLogRotateAt = 16 << 20
		if size > 16<<20 {
			_ = os.Remove(logPath + ".1")
			if os.Rename(logPath, logPath+".1") == nil {
				size = 0
			} else {
				p.reqLogRotateAt = size + 4<<20
			}
		}
		f, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0600)
		if err != nil {
			return
		}
		_ = f.Chmod(0600)
		p.reqLogFile, p.reqLogSize = f, size
	}
	line := redactURLsForLog(fmt.Sprintf(format, args...))
	n, err := p.reqLogFile.WriteString(time.Now().Format("15:04:05.000") + " " + line + "\n")
	if err != nil || p.reqLogSize+int64(n) > p.reqLogRotateAt {
		_ = p.reqLogFile.Close()
		p.reqLogFile = nil
		return
	}
	p.reqLogSize += int64(n)
}

func (p *ProxyServer) scheduleMapPrefetch(target string, id int64) {
	if !p.prefetch || p.cacheDir == "" || id <= 0 {
		return
	}
	if _, bad := p.neg.Hit(target); bad {
		return
	}
	p.prefetchMu.Lock()
	if p.prefetchSeen == nil {
		p.prefetchSeen = make(map[int64]time.Time)
	}
	if last, ok := p.prefetchSeen[id]; ok && time.Since(last) < prefetchCooldown {
		p.prefetchMu.Unlock()
		return
	}
	if len(p.prefetchSeen) > 8192 {
		now := time.Now()
		maps.DeleteFunc(p.prefetchSeen, func(_ int64, v time.Time) bool { return now.Sub(v) > time.Hour })
	}
	p.prefetchSeen[id] = time.Now()
	p.prefetchMu.Unlock()

	p.prefetchPool.Submit(Job{Target: target, ID: id, Depth: 0})
}

func (p *ProxyServer) processPrefetchJob(ctx context.Context, job Job) {
	mapURL := job.Target
	cacheFilePath := p.assetCachePath(mapURL)
	if _, err := os.Stat(cacheFilePath); err != nil {
		if ok, _, status, errText := p.warmAssetCacheDetail(ctx, mapURL); !ok {
			if status == http.StatusForbidden || status == http.StatusNotFound {
				p.prefetchLog("[PREFETCH] map %d not present upstream (status=%d)", job.ID, status)
			} else {
				p.prefetchLog("[PREFETCH] map %d json fetch failed status=%d err=%q", job.ID, status, errText)
			}
			return
		}
	}
	body, err := ReadFileLimited(cacheFilePath, prefetchMapJSONReadMax)
	if err != nil || len(body) == 0 {
		return
	}
	prefix := strings.TrimSuffix(mapURL, "/maps/"+strconv.FormatInt(job.ID, 10)+".json")
	neighbours := mapJSONNeighbours(body)
	newTiles, cachedTiles, totalTiles := 0, 0, 0
	if job.Depth <= p.prefetchTilesDepth {
		for _, tileURL := range mapTileURLs(body, prefix) {
			totalTiles++
			if ok, already := p.warmAssetCache(ctx, tileURL); already {
				cachedTiles++
			} else if ok {
				newTiles++
			}
		}
	}
	p.prefetchLog("[PREFETCH] map %d d%d neighbours=%d tiles new=%d cached=%d total=%d",
		job.ID, job.Depth, len(neighbours), newTiles, cachedTiles, totalTiles)
	if job.Depth >= p.prefetchRadius {
		return
	}
	for _, nid := range neighbours {
		p.prefetchMu.Lock()
		last, ok := p.prefetchSeen[nid]
		skip := ok && time.Since(last) < prefetchCooldown
		if !skip {
			p.prefetchSeen[nid] = time.Now()
		}
		p.prefetchMu.Unlock()
		if !skip {
			p.prefetchPool.Submit(Job{Target: prefix + "/maps/" + strconv.FormatInt(nid, 10) + ".json", ID: nid, Depth: job.Depth + 1})
		}
	}
}

func mapJSONID(path string) int64 {
	if m := reMapJSONPath.FindStringSubmatch(path); m != nil {
		if id, err := strconv.ParseInt(m[1], 10, 64); err == nil {
			return id
		}
	}
	return 0
}

func mapJSONNeighbours(body []byte) []int64 {
	m := reMapHeader.FindSubmatch(body[:min(len(body), 300)])
	if m == nil {
		return nil
	}
	var out []int64
	for _, g := range m[2:] {
		if id, err := strconv.ParseInt(string(g), 10, 64); err == nil && id > 0 && !slices.Contains(out, id) {
			out = append(out, id)
		}
	}
	return out
}

func mapTileURLs(body []byte, prefix string) []string {
	matches := reAtlasEntry.FindAllSubmatch(body, prefetchMaxTilesPerMap+1)
	out := make([]string, 0, len(matches))
	for _, m := range matches {
		if !bytes.Contains(m[2], []byte(`"sx"`)) {
			continue
		}
		dir, ext := "png", ".png"
		if bytes.Contains(m[2], []byte(`"jpg"`)) {
			dir, ext = "jpg", ".jpg"
		}
		out = append(out, prefix+"/gfx/world/"+dir+"/"+string(m[1])+ext)
		if len(out) == prefetchMaxTilesPerMap {
			break
		}
	}
	return out
}

func (p *ProxyServer) tryServeCached(w http.ResponseWriter, r *http.Request, targetStr, assetPath, cacheFilePath string) bool {
	served := false
	defer func() {
		if served {
			atomic.AddUint64(&p.cacheHits, 1)
		} else {
			atomic.AddUint64(&p.cacheMisses, 1)
		}
	}()
	fi, err := os.Stat(cacheFilePath)
	if err != nil {
		return false
	}
	if fi.Size() <= 0 {
		_ = os.Remove(cacheFilePath)
		_ = os.Remove(cacheFilePath + ".meta")
		return false
	}
	if time.Since(fi.ModTime()) > assetCacheTTL {
		_ = os.Remove(cacheFilePath)
		_ = os.Remove(cacheFilePath + ".meta")
		return false
	}
	f, err := os.Open(cacheFilePath)
	if err != nil {
		return false
	}
	defer f.Close()
	h := w.Header()
	setCORSHeaders(h, r, "GET, POST, OPTIONS, HEAD")
	setAssetCacheHeaders(h, assetPath, fi.Size())
	metaBytes, _ := os.ReadFile(cacheFilePath + ".meta")
	if mimeType := cmp.Or(strings.TrimSpace(string(metaBytes)), DetectMimeType(assetPath)); mimeType != "" {
		h.Set("Content-Type", mimeType)
	}
	http.ServeContent(w, r, assetPath, fi.ModTime(), f)
	served = true
	p.mirrorCachedFile(targetStr, cacheFilePath)
	if id := mapJSONID(assetPath); id > 0 {
		p.scheduleMapPrefetch(targetStr, id)
	}
	return true
}

func stripCacheGeneration(rawQuery string) string {
	if rawQuery == "" || !strings.Contains(rawQuery, "bv") {
		return rawQuery
	}
	parts := strings.Split(rawQuery, "&")
	kept := parts[:0]
	for _, part := range parts {
		if part == "bv" || strings.HasPrefix(part, "bv=") {
			continue
		}
		kept = append(kept, part)
	}
	return strings.Join(kept, "&")
}

func (p *ProxyServer) handleCDNRelay(w http.ResponseWriter, r *http.Request) {
	setCORSHeaders(w.Header(), r, "GET, HEAD, OPTIONS")
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "Method Not Allowed", http.StatusMethodNotAllowed)
		return
	}
	rest := strings.TrimPrefix(r.URL.Path, "/__cdn/")
	if rest == "" || rest == "__probe" {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	slash := strings.IndexByte(rest, '/')
	if slash <= 0 {
		http.Error(w, "Bad relay target", http.StatusBadRequest)
		return
	}
	host, assetPath := rest[:slash], rest[slash:]
	hostLower := strings.ToLower(host)
	cdn := hostLower == "cdn.ankama.com" || hostLower == "cdn.ankama-games.com" ||
		strings.HasSuffix(hostLower, ".cdn.ankama.com") || strings.HasSuffix(hostLower, ".cdn.ankama-games.com")
	static := strings.EqualFold(hostLower, "static.ankama.com")
	if !cdn && !static {
		http.Error(w, "Host not allowed", http.StatusForbidden)
		return
	}
	targetStr := "https://" + host + assetPath
	if q := stripCacheGeneration(r.URL.RawQuery); q != "" {
		targetStr += "?" + q
	}
	if !isAllowedAssetURL(targetStr) {
		http.Error(w, "Host not allowed", http.StatusForbidden)
		return
	}
	if p.applyModRules(w, r, targetStr) {
		return
	}
	reqStart := time.Now()
	var cacheFilePath string
	if p.cacheDir != "" && isCacheAssetURL(targetStr) && !isVolatileCacheURL(targetStr) {
		cacheFilePath = p.assetCachePath(targetStr)
		if p.tryServeCached(w, r, targetStr, assetPath, cacheFilePath) {
			if !p.quiet {
				log.Printf("[RELAY] HIT %s", redactURLsForLog(targetStr))
			}
			p.requestLog("HIT %s", targetStr)
			return
		}
	}
	if status, bad := p.neg.Hit(targetStr); bad {
		setCORSHeaders(w.Header(), r, "GET, HEAD, OPTIONS")
		w.WriteHeader(status)
		p.requestLog("%d 0ms negative-cache %s", status, targetStr)
		return
	}
	outReq, err := http.NewRequestWithContext(r.Context(), r.Method, targetStr, nil)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	outReq.Header.Set("User-Agent", p.ua)
	outReq.Header.Set("Referer", p.referer)
	outReq.Header.Set("Origin", p.refererRoot)
	outReq.Header.Set("Accept", "*/*")
	for _, k := range []string{"Cookie", "Range", "If-None-Match", "If-Modified-Since"} {
		if v := r.Header.Get(k); v != "" {
			outReq.Header.Set(k, v)
		}
	}
	atomic.AddInt64(&p.clientInflight, 1)
	defer atomic.AddInt64(&p.clientInflight, -1)
	resp, err := p.client.Do(outReq)
	if err != nil {
		p.requestLog("ERR %dms %s (%v)", time.Since(reqStart).Milliseconds(), targetStr, err)
		http.Error(w, "Relay Error: "+err.Error(), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	wh := w.Header()
	copyHeaderFiltered(wh, resp.Header, hopRespHeaders)
	setCORSHeaders(wh, r, "GET, HEAD, OPTIONS")
	switch resp.StatusCode {
	case http.StatusOK:
		setAssetCacheHeaders(wh, targetStr, resp.ContentLength)
		p.neg.Clear(targetStr)
	case http.StatusForbidden, http.StatusNotFound:
		p.neg.Store(targetStr, resp.StatusCode)
	}
	if !p.quiet {
		log.Printf("[RELAY] %d %s", resp.StatusCode, redactURLsForLog(targetStr))
	}
	p.requestLog("%d %dms %s", resp.StatusCode, time.Since(reqStart).Milliseconds(), targetStr)
	w.WriteHeader(resp.StatusCode)
	if cacheFilePath == "" || resp.StatusCode != http.StatusOK || r.Method != http.MethodGet {
		buf := bufPool.Get().([]byte)
		_, _ = io.CopyBuffer(w, resp.Body, buf)
		bufPool.Put(buf)
		return
	}
	if err := p.storeCacheEntry(targetStr, assetPath, cacheFilePath, resp.Header.Get("Content-Type"), resp.Body, resp.ContentLength, w); err != nil {
		log.Printf("[PROXY] store cache entry: %v", err)
	}
}

func (p *ProxyServer) warmAssetCache(ctx context.Context, target string) (bool, bool) {
	ok, already, _, _ := p.warmAssetCacheDetail(ctx, target)
	return ok, already
}

func (p *ProxyServer) warmAssetCacheDetail(ctx context.Context, target string) (bool, bool, int, string) {
	if p.cacheDir == "" || !isCacheAssetURL(target) || !isAllowedAssetURL(target) || isVolatileCacheURL(target) {
		return false, false, 0, "not cacheable"
	}
	cacheFilePath := p.assetCachePath(target)
	if fi, err := os.Stat(cacheFilePath); err == nil {
		if time.Since(fi.ModTime()) <= assetCacheTTL {
			p.mirrorCachedFile(target, cacheFilePath)
			return true, true, 200, ""
		}
		_ = os.Remove(cacheFilePath)
		_ = os.Remove(cacheFilePath + ".meta")
	}
	if st, bad := p.neg.Hit(target); bad {
		return false, false, st, "negative-cached (recent upstream 4xx)"
	}
	type warmRes struct {
		claimed atomic.Bool
		ok      bool
		status  int
		errTxt  string
	}
	ch := p.warmSF.DoChan(target, func() (any, error) {
		req, err := http.NewRequestWithContext(context.WithoutCancel(ctx), http.MethodGet, target, nil)
		if err != nil {
			return &warmRes{ok: false, status: 0, errTxt: "request: " + err.Error()}, nil
		}
		req.Header.Set("User-Agent", p.ua)
		req.Header.Set("Referer", p.referer)
		req.Header.Set("Origin", p.refererRoot)
		req.Header.Set("Accept", "*/*")
		for i := 0; i < 100 && atomic.LoadInt64(&p.clientInflight) > 0; i++ {
			if !func() bool { t := time.NewTimer(50*time.Millisecond); defer t.Stop(); select { case <-t.C: return true; case <-ctx.Done(): return false } }() {
				return &warmRes{ok: false, status: 0, errTxt: "canceled while yielding to client traffic"}, nil
			}
		}
		resp, err := p.client.Do(req)
		if err != nil {
			return &warmRes{ok: false, status: 0, errTxt: "fetch: " + err.Error()}, nil
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			p.neg.Store(target, resp.StatusCode)
			return &warmRes{ok: false, status: resp.StatusCode}, nil
		}
		p.neg.Clear(target)
		if err := p.storeCacheEntry(target, "", cacheFilePath, resp.Header.Get("Content-Type"), io.LimitReader(resp.Body, 64<<20), resp.ContentLength, nil); err != nil {
			return &warmRes{ok: false, status: resp.StatusCode, errTxt: err.Error()}, nil
		}
		return &warmRes{ok: true, status: resp.StatusCode}, nil
	})
	select {
	case res := <-ch:
		wr := res.Val.(*warmRes)
		if wr.claimed.CompareAndSwap(false, true) {
			return wr.ok, false, wr.status, wr.errTxt
		}
		if fi, err := os.Stat(cacheFilePath); err == nil && time.Since(fi.ModTime()) <= assetCacheTTL {
			p.mirrorCachedFile(target, cacheFilePath)
			return true, true, 200, ""
		}
		return false, false, 0, "in-flight warm did not produce a cache entry"
	case <-ctx.Done():
		return false, false, 0, "canceled while waiting for in-flight warm"
	}
}





func (p *ProxyServer) precacheMaps(ctx context.Context, assetsURL, spec string, workers int) {
	if assetsURL == "" || spec == "" {
		return
	}
	workers = max(workers, 1)
	base := strings.TrimRight(assetsURL, "/")
	log.Printf("[PRECACHE] Warming maps from %s/maps/*.json (workers=%d)", redactURLsForLog(base), workers)
	var fetched, cached, failed, total int64
	var eg errgroup.Group
	eg.SetLimit(workers)
	for _, part := range strings.Split(spec, ",") {
		if part = strings.TrimSpace(part); part == "" {
			continue
		}
		var lo, hi int64
		if lStr, hStr, ok := strings.Cut(part, "-"); ok && lStr != "" {
			l, errL := strconv.ParseInt(strings.TrimSpace(lStr), 10, 64)
			h, _ := strconv.ParseInt(strings.TrimSpace(hStr), 10, 64)
			if errL != nil {
				continue
			}
			lo, hi = l, h
		} else if v, err := strconv.ParseInt(part, 10, 64); err == nil {
			lo, hi = v, v
		}
		if lo < 1 {
			continue
		}
		hi = min(max(hi, lo), 2_000_000_000, lo+200_000)
		for id := lo; id <= hi; id++ {
			if ctx.Err() != nil {
				break
			}
			eg.Go(func() error {
				if ctx.Err() != nil {
					return nil
				}
				ok, already := p.warmAssetCache(ctx, base+"/maps/"+strconv.Itoa(int(id))+".json")
				n := atomic.AddInt64(&total, 1)
				switch {
				case already:
					atomic.AddInt64(&cached, 1)
				case ok:
					atomic.AddInt64(&fetched, 1)
				default:
					atomic.AddInt64(&failed, 1)
				}
				if !p.quiet && n%500 == 0 {
					log.Printf("[PRECACHE] %d processed (fetched=%d cached=%d failed=%d)",
						n, atomic.LoadInt64(&fetched), atomic.LoadInt64(&cached), atomic.LoadInt64(&failed))
				}
				return nil
			})
		}
	}
	if err := eg.Wait(); err != nil {
		log.Printf("[PROXY] wait group: %v", err)
	}
	log.Printf("[PRECACHE] done: total=%d fetched=%d cached=%d failed=%d",
		atomic.LoadInt64(&total), atomic.LoadInt64(&fetched), atomic.LoadInt64(&cached), atomic.LoadInt64(&failed))
}



func (p *ProxyServer) runMapCrawler(ctx context.Context, assetsURL string, seeds []int64, maxMaps int, crawlRate float64, withTiles bool) {
	if p.cacheDir == "" {
		p.prefetchLog("[CRAWL] no -cache directory; skipping")
		return
	}
	base := strings.TrimRight(assetsURL, "/")
	if base == "" {
		return
	}
	if crawlRate <= 0 {
		crawlRate = 1
	} else if crawlRate > 50 {
		crawlRate = 50
	}
	limiter := rate.NewLimiter(rate.Limit(crawlRate), 1)
	p.prefetchLog("[CRAWL] start base=%s seeds=%d max=%d rate=%.1f/s tiles=%t", base, len(seeds), maxMaps, crawlRate, withTiles)

	visited := make(map[int64]struct{}, 8192)
	queue := slices.Clone(seeds)
	fetched, reused, failed := 0, 0, 0
	for len(queue) > 0 && ctx.Err() == nil {
		if maxMaps > 0 && len(visited) >= maxMaps {
			break
		}
		id := queue[0]
		queue = queue[1:]
		if id <= 0 {
			continue
		}
		if _, dup := visited[id]; dup {
			continue
		}
		visited[id] = struct{}{}

		mapURL := base + "/maps/" + strconv.FormatInt(id, 10) + ".json"
		cacheFilePath := p.assetCachePath(mapURL)
		if _, err := os.Stat(cacheFilePath); err != nil {
			if limiter.Wait(ctx) != nil {
				break
			}
			if ok, _, status, errText := p.warmAssetCacheDetail(ctx, mapURL); !ok {
				failed++
				p.prefetchLog("[CRAWL] map %d json failed status=%d err=%q", id, status, errText)
				continue
			}
			fetched++
		} else {
			reused++
			p.mirrorCachedFile(mapURL, cacheFilePath)
		}

		body, err := ReadFileLimited(cacheFilePath, prefetchMapJSONReadMax)
		if err != nil || len(body) == 0 {
			continue
		}
		for _, nid := range mapJSONNeighbours(body) {
			if _, dup := visited[nid]; !dup {
				queue = append(queue, nid)
			}
		}
		if withTiles {
			prefix := strings.TrimSuffix(mapURL, "/maps/"+strconv.FormatInt(id, 10)+".json")
			for _, tileURL := range mapTileURLs(body, prefix) {
				if ctx.Err() != nil {
					break
				}
				if _, err := os.Stat(p.assetCachePath(tileURL)); err == nil {
					continue
				}
				if limiter.Wait(ctx) != nil {
					break
				}
				p.warmAssetCache(ctx, tileURL)
			}
		}
		if n := len(visited); n%100 == 0 {
			p.prefetchLog("[CRAWL] visited=%d queued=%d current=%d fetched=%d reused=%d failed=%d",
				n, len(queue), id, fetched, reused, failed)
		}
	}
	p.prefetchLog("[CRAWL] done visited=%d queued=%d fetched=%d reused=%d failed=%d", len(visited), len(queue), fetched, reused, failed)
}

func (p *ProxyServer) handleHTTP(w http.ResponseWriter, r *http.Request) {
	targetURL := r.URL
	targetURL.Scheme = cmp.Or(targetURL.Scheme, "http")
	targetURL.Host = cmp.Or(targetURL.Host, r.Host)
	if targetURL.Host == "" {
		http.Error(w, "Bad Request: Missing host", http.StatusBadRequest)
		return
	}
	if (strings.HasSuffix(targetURL.Path, "/__disguise.js") || strings.HasSuffix(targetURL.Path, "/mobile-disguise.js")) && p.getDisguiseContent() != "" {
		h := w.Header()
		h.Set("Content-Type", "application/javascript; charset=utf-8")
		setCORSHeaders(h, r, "GET, OPTIONS")
		h.Set("Cache-Control", "no-cache")
		h.Set("Content-Length", strconv.Itoa(len(p.disguiseBytes)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(p.disguiseBytes)
		return
	}
	if !isAllowedDestinationHost(targetURL.Hostname()) {
		http.Error(w, "Destination not allowed", http.StatusForbidden)
		return
	}
	targetStr := targetURL.String()
	var cacheFilePath string
	if p.cacheDir != "" && r.Method == http.MethodGet && isCacheAssetURL(targetStr) && !isVolatileCacheURL(targetStr) {
		cacheFilePath = p.assetCachePath(targetStr)
		if p.tryServeCached(w, r, targetStr, targetURL.Path, cacheFilePath) {
			return
		}
	}
	outReq, err := http.NewRequestWithContext(r.Context(), r.Method, targetStr, r.Body)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	copyHeaderFiltered(outReq.Header, r.Header, hopReqHeaders)
	p.sanitizeRequestHeaders(outReq.Header)
	p.applyHotlinkHeaders(outReq.Header, targetURL.Host)
	if ae := outReq.Header.Get("Accept-Encoding"); ae != "" {
		if filtered := filterAcceptEncoding(ae); filtered != ae {
			outReq.Header.Set("Accept-Encoding", filtered)
		}
	}
	resp, err := p.client.Do(outReq)
	if err != nil {
		http.Error(w, "Proxy Error: "+err.Error(), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	wh := w.Header()
	copyHeaderFiltered(wh, resp.Header, hopRespHeaders)
	setCORSHeaders(wh, r, "GET, POST, OPTIONS, HEAD")
	if resp.StatusCode == http.StatusOK && cacheFilePath != "" {
		setAssetCacheHeaders(wh, targetStr, resp.ContentLength)
	}
	ct := resp.Header.Get("Content-Type")
	isHTML := (strings.Contains(ct, "text/html") || strings.HasSuffix(strings.ToLower(targetURL.Path), ".html")) && resp.StatusCode == http.StatusOK

	var bodyReader io.Reader = resp.Body
	isGzip := strings.EqualFold(resp.Header.Get("Content-Encoding"), "gzip")
	if isGzip && (isHTML || cacheFilePath != "") {
		if gzReader, gzErr := gzip.NewReader(resp.Body); gzErr == nil {
			defer gzReader.Close()
			bodyReader = gzReader
			wh.Del("Content-Encoding")
			wh.Del("Content-Length")
			isGzip = false
		}
	}
	if isHTML {
		wh.Del("Content-Security-Policy")
		wh.Del("Content-Security-Policy-Report-Only")
		if bodyBytes, readErr := io.ReadAll(io.LimitReader(bodyReader, 16<<20)); readErr == nil {
			if !bytes.Contains(bodyBytes, []byte("mobile-disguise.js")) && !bytes.Contains(bodyBytes, []byte("__disguise.js")) {
				bodyBytes = p.injectDisguise(bodyBytes)
			}
			wh.Set("Content-Length", strconv.Itoa(len(bodyBytes)))
			w.WriteHeader(resp.StatusCode)
			_, _ = w.Write(bodyBytes)
			return
		}
	}
	w.WriteHeader(resp.StatusCode)
	if cacheFilePath != "" && resp.StatusCode == http.StatusOK && !isGzip {
		expLen := resp.ContentLength
		if resp.Header.Get("Content-Encoding") != "" {
			expLen = -1
		}
		if err := p.storeCacheEntry(targetStr, targetURL.Path, cacheFilePath, ct, bodyReader, expLen, w); err != nil {
			log.Printf("[PROXY] store cache entry: %v", err)
		}
		return
	}
	buf := bufPool.Get().([]byte)
	_, _ = io.CopyBuffer(w, bodyReader, buf)
	bufPool.Put(buf)
}

func NewProxyServer(resolver *Resolver, upstream, cacheDir string, quiet bool, port int, authToken, serial, uuid, model, manufacturer, ua, glVendor, glRenderer, maxTextureSize, referer string) *ProxyServer {
	model = cmp.Or(model, "SM-A515F")
	manufacturer = cmp.Or(manufacturer, "samsung")
	ua = cmp.Or(ua, "Mozilla/5.0 (Linux; Android 10; SM-A515F Build/QP1A.190711.020) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/112.0.5615.137 Mobile Safari/537.36")
	referer = cmp.Or(referer, "https://www.dofus-touch.com/")
	refererRoot := referer
	if u, err := url.Parse(referer); err == nil && u.Scheme != "" && u.Host != "" {
		refererRoot = u.Scheme + "://" + u.Host
	}
	upstreamChain := parseUpstreamList(upstream)
	var upstreamPrimary *url.URL
	if len(upstreamChain) > 0 {
		upstreamPrimary = upstreamChain[0]
	}
	if cacheDir != "" {
		if err := os.MkdirAll(cacheDir, 0755); err != nil {
			log.Printf("[PROXY] mkdir cache %s: %v", cacheDir, err)
		}
	}
	isSocks := upstreamPrimary != nil && strings.HasPrefix(strings.ToLower(upstreamPrimary.Scheme), "socks5")
	dialer := &net.Dialer{Timeout: 5 * time.Second, KeepAlive: 30 * time.Second}
	transport := &http.Transport{
		MaxIdleConns:        200,
		MaxIdleConnsPerHost: 50,
		IdleConnTimeout:     90 * time.Second,
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			if isSocks {
				base := &net.Dialer{Timeout: 6 * time.Second, KeepAlive: 30 * time.Second}
				dialer, err := xproxy.SOCKS5("tcp", ensureHostPort(upstreamPrimary.Host, "1080"), func() *xproxy.Auth {
					if upstreamPrimary == nil || upstreamPrimary.User == nil {
						return nil
					}
					pass, _ := upstreamPrimary.User.Password()
					return &xproxy.Auth{User: upstreamPrimary.User.Username(), Password: pass}
				}(), base)
				if err != nil {
					return nil, err
				}
				if cd, ok := dialer.(xproxy.ContextDialer); ok {
					return cd.DialContext(ctx, "tcp", addr)
				}
				return dialer.Dial("tcp", addr)
			}
			return dialer.DialContext(ctx, network, resolver.ResolveAddr(ctx, addr, "80"))
		},
	}
	if upstreamPrimary != nil && !isSocks {
		transport.Proxy = http.ProxyURL(upstreamPrimary)
	}
	return &ProxyServer{
		hopIdx:         make(map[string]hopProbe),
		resolver:       resolver,
		cacheDir:       cacheDir,
		cacheBudget:    NewBudget(200 << 20),
		cachePool:      NewBufferPool(64 << 10),
		neg:            NewNegativeCache(prefetchNegativeTTL),
		quiet:          quiet,
		port:           port,
		authToken:      authToken,
		serial:         serial,
		uuid:           uuid,
		model:          model,
		manufacturer:   manufacturer,
		ua:             ua,
		glVendor:       glVendor,
		glRenderer:     glRenderer,
		maxTextureSize: maxTextureSize,
		referer:        referer,
		refererRoot:    refererRoot,
		upstreamURL:    upstreamPrimary,
		upstreams:      upstreamChain,
		client: &http.Client{
			Transport:     transport,
			Timeout:       60 * time.Second,
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
	}
}

func newAssetClient(ups []*url.URL, resolver *Resolver) *http.Client {
	dialer := &net.Dialer{Timeout: 8 * time.Second, KeepAlive: 30 * time.Second}
	transport := &http.Transport{
		MaxIdleConns:        128,
		MaxIdleConnsPerHost: 32,
		IdleConnTimeout:     60 * time.Second,
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			var u *url.URL
			if len(ups) == 1 {
				u = ups[0]
			} else if len(ups) > 1 {
				u = ups[int(atomic.AddUint32(&assetProxyCursor, 1))%len(ups)]
			}
			if u == nil {
				return dialer.DialContext(ctx, network, addr)
			}
			if strings.HasPrefix(strings.ToLower(u.Scheme), "socks5") {
				base := &net.Dialer{Timeout: 8 * time.Second, KeepAlive: 30 * time.Second}
				dialer2, err := xproxy.SOCKS5("tcp", ensureHostPort(u.Host, "1080"), func() *xproxy.Auth {
					if u == nil || u.User == nil {
						return nil
					}
					pass, _ := u.User.Password()
					return &xproxy.Auth{User: u.User.Username(), Password: pass}
				}(), base)
				if err != nil {
					return nil, err
				}
				if cd, ok := dialer2.(xproxy.ContextDialer); ok {
					return cd.DialContext(ctx, "tcp", addr)
				}
				return dialer2.Dial("tcp", addr)
			}
			host, portStr, err := net.SplitHostPort(addr)
			if err != nil {
				host, portStr = addr, "80"
			}
			conn, err := dialer.DialContext(ctx, network, ensureHostPort(u.Host, "80"))
			if err != nil {
				return nil, err
			}
			if err := conn.SetDeadline(time.Now().Add(8 * time.Second)); err != nil {
				log.Printf("[PROXY] set deadline: %v", err)
				_ = conn.Close()
				return nil, err
			}
			port := 80
			if n, err := strconv.Atoi(portStr); err == nil && n > 0 && n <= 65535 {
				port = n
			}
			userinfo := ""
			if u != nil && u.User != nil {
				userinfo = u.User.String()
			}
			if err := connectThrough(conn, u.Scheme, host, port, userinfo, ""); err != nil {
				_ = conn.Close()
				return nil, err
			}
			if err := conn.SetDeadline(time.Time{}); err != nil {
				log.Printf("[PROXY] clear deadline: %v", err)
			}
			return conn, nil
		},
	}
	return &http.Client{Transport: transport, Timeout: 60 * time.Second}
}

func main() {
	cfg := map[string]string{}
	cfgPath := ""
	args := os.Args[1:]
	for i, a := range args {
		if (a == "-config" || a == "--config") && i+1 < len(args) {
			cfgPath = args[i+1]
		}
		for _, pfx := range []string{"-config=", "--config="} {
			if v, ok := strings.CutPrefix(a, pfx); ok {
				cfgPath = v
			}
		}
	}
	if cfgPath != "" {
		raw, err := os.ReadFile(cfgPath)
		if err != nil {
			log.Printf("[CONFIG] %s not readable (%v); using flags only", cfgPath, err)
		} else {
			for _, line := range strings.Split(string(raw), "\n") {
				line = strings.TrimSpace(line)
				if line == "" || strings.ContainsAny(line[:1], "#;[") {
					continue
				}
				if k, v, ok := strings.Cut(line, "="); ok && strings.TrimSpace(k) != "" {
					cfg[strings.ToLower(strings.TrimSpace(k))] = strings.TrimSpace(v)
				}
			}
		}
	}
	defStr := func(k, fb string) string {
		if v := os.Getenv("DOFUS_" + strings.ToUpper(k)); v != "" {
			return v
		}
		return cmp.Or(cfg[k], fb)
	}
	defInt := func(k string, fb int) int {
		if v := os.Getenv("DOFUS_" + strings.ToUpper(k)); v != "" {
			if n, err := strconv.Atoi(v); err == nil {
				return n
			}
		}
		if n, err := strconv.Atoi(cfg[k]); err == nil && cfg[k] != "" {
			return n
		}
		return fb
	}
	defBool := func(k string, fb bool) bool {
		switch strings.ToLower(cfg[k]) {
		case "1", "true", "yes", "on":
			return true
		case "0", "false", "no", "off":
			return false
		}
		return fb
	}
	defDuration := func(k string, fb time.Duration) time.Duration {
		if d, err := time.ParseDuration(cfg[k]); err == nil && cfg[k] != "" {
			return d
		}
		return fb
	}

	port := flag.Int("port", defInt("port", 8880), "Local listening port for HTTP/CONNECT proxy")
	host := flag.String("host", defStr("host", "127.0.0.1"), "Host address to bind the proxy server to")
	upstream := flag.String("upstream", defStr("upstream", ""), "Upstream proxy URL, or a comma-separated chain of them (http://ip:port or socks5://ip:port)")
	cdnProxy := flag.String("cdn-upstream", defStr("cdn_upstream", ""), "Separate upstream for asset downloads, so they do not queue behind the game socket")
	exitProxy := flag.String("exit-proxy", defStr("exit_proxy", ""), "Fixed exit proxy reached through -upstream hops. Keeps one exit IP across hop failures.")
	dnsServer := flag.String("dns", defStr("dns", ""), "Custom DNS server to query (optional, default: system DNS)")
	cacheDir := flag.String("cache", defStr("cache", "proxy_cache"), "Directory to cache static game assets (optional)")
	quiet := flag.Bool("quiet", defBool("quiet", false), "Quiet mode (suppress request logs)")
	logPath := flag.String("log", defStr("log", ""), "Explicit log file (default: <cache>/proxy.log when -quiet is set)")
	allowDirect := flag.Bool("allow-direct", defBool("allow_direct", false), "Fall back to a DIRECT connection when the upstream dies (EXPOSES THE REAL IP; off by default)")
	configFlag := flag.String("config", cfgPath, "INI file with defaults for every flag (key=value, sections ignored)")
	token := flag.String("token", "", "Deprecated alias for -admin-token")
	adminTokenFlag := flag.String("admin-token", "", "Bearer token for local admin routes (default: DOFUS_RUN_TOKEN or the shared secret file; DOFUS_LOCAL_SECRET_FILENAME defaults to local_secret)")
	allowHosts := flag.String("allow-hosts", defStr("allow_hosts", ""), "Extra comma-separated destination hosts the proxy may reach (OAuth/CDN)")
	serial := flag.String("serial", "", "Hardware serial number to interpolate into disguise scripts")
	uuid := flag.String("uuid", "", "Device UUID to interpolate into disguise scripts")
	model := flag.String("model", "", "Device model name to interpolate into disguise scripts (e.g. SM-A515F)")
	manufacturer := flag.String("manufacturer", "", "Device manufacturer to interpolate (e.g. samsung)")
	ua := flag.String("ua", "", "Device User-Agent string to interpolate into disguise scripts")
	glVendor := flag.String("gl-vendor", "", "OpenGL vendor string to interpolate (e.g. Qualcomm)")
	glRenderer := flag.String("gl-renderer", "", "OpenGL renderer string to interpolate (e.g. Adreno (TM) 620)")
	maxTextureSize := flag.String("texture-size", "", "Maximum GL texture size to interpolate (e.g. 16384)")
	referer := flag.String("referer", defStr("referer", "https://www.dofus-touch.com/"), "Referer/Origin sent on CDN asset fetches (hotlink protection bypass)")
	assetsURL := flag.String("assets-url", "", "Assets base URL for map precaching, e.g. https://dofustouch.cdn.ankama.com/assets/<version>")
	precacheSpec := flag.String("precache-maps", "", "Map IDs to precache into -cache, e.g. \"1-20000\" or \"7442,10354\" (requires -assets-url)")
	precacheWorkers := flag.Int("precache-workers", 4, "Parallel workers for -precache-maps")
	prefetchNeighbours := flag.Bool("prefetch-neighbours", true, "Warm neighbour map JSONs and tiles into -cache whenever a map is loaded")
	prefetchRadius := flag.Int("prefetch-radius", 2, "Map graph depth warmed for JSON (1=direct neighbours, 2=neighbours of neighbours)")
	prefetchTilesDepth := flag.Int("prefetch-tiles-depth", 1, "Graph depth at which map tile images (gfx/world/*) are warmed")
	prefetchWorkers := flag.Int("prefetch-workers", 3, "Parallel workers for neighbour prefetch")
	crawlSpec := flag.String("crawl", "", "Graph crawl seeds: BFS the map neighbour graph from these map IDs, warming JSON (+tiles with -crawl-tiles) into -cache (requires -assets-url)")
	crawlMax := flag.Int("crawl-max", 0, "Stop the crawl after this many maps (0 = unlimited)")
	crawlRate := flag.Float64("crawl-rate", 3, "Max upstream CDN requests per second during the crawl")
	crawlTiles := flag.Bool("crawl-tiles", false, "Also warm tile images for every crawled map")
	modsDir := flag.String("mods-dir", defStr("mods_dir", ""), "Directory containing a mods rules.json (default: <cache>/mods)")
	loginHostFlag := flag.String("login-host", "", "Host that the client's virtual origin (dofus.local) is mapped to (default: the production login proxy)")
	assetCacheTTLFlag := flag.Duration("asset-cache-ttl", defDuration("asset_cache_ttl", assetCacheTTL), "TTL for cached static assets")
	prefetchCooldownFlag := flag.Duration("prefetch-cooldown", defDuration("prefetch_cooldown", prefetchCooldown), "Cooldown between prefetch operations")
	prefetchMaxTilesFlag := flag.Int("prefetch-max-tiles", defInt("prefetch_max_tiles", prefetchMaxTilesPerMap), "Max tiles prefetched per map")
	prefetchQueueSizeFlag := flag.Int("prefetch-queue-size", defInt("prefetch_queue_size", prefetchQueueSize), "Max items in the prefetch queue")
	flag.Parse()
	loginHost = cmp.Or(*loginHostFlag, loginHost)
	if *assetCacheTTLFlag > 0 { assetCacheTTL = *assetCacheTTLFlag }
	if *prefetchCooldownFlag > 0 { prefetchCooldown = *prefetchCooldownFlag }
	if *prefetchQueueSizeFlag > 0 { prefetchQueueSize = *prefetchQueueSizeFlag }
	if *prefetchMaxTilesFlag > 0 { prefetchMaxTilesPerMap = *prefetchMaxTilesFlag }

	if !isLoopbackBindHost(*host) {
		log.Fatalf("[FATAL] refusing to bind %q: the relay must listen on a loopback address (127.0.0.1, ::1 or localhost)", *host)
	}
	adminToken := cmp.Or(strings.TrimSpace(*adminTokenFlag), strings.TrimSpace(*token), readLocalSecret())
	setExtraAllowedHosts(*allowHosts)
	if adminToken == "" {
		log.Printf("[SECURITY] no admin token available; /__files, /__warm, /__delete, /__health, /__telemetry and /__audit will refuse every request")
	} else {
		log.Printf("[SECURITY] admin routes require the per-run bearer token")
	}

	log.SetFlags(log.Ldate | log.Ltime)
	if *configFlag != "" {
		log.Printf("[CONFIG] loaded %s", *configFlag)
	}
	target := *logPath
	if target == "" && *quiet && *cacheDir != "" {
		target = filepath.Join(*cacheDir, "proxy.log")
	}
	if target != "" {
		if dir := filepath.Dir(target); dir != "" {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				log.Printf("[PROXY] mkdir %s: %v", dir, err)
			}
		}
		if f, err := os.OpenFile(target, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600); err == nil {
			_ = f.Chmod(0o600)
			log.SetOutput(f)
			log.Printf("[CONFIG] logging to %s", target)
		} else {
			log.Printf("[CONFIG] cannot open %s: %v", target, err)
		}
	}
	resolver := NewResolver(*dnsServer, 10*time.Minute)

	if *upstream != "" && strings.TrimSpace(*exitProxy) == "" {
		firstUpstream, _, _ := strings.Cut(*upstream, ",")
		if u, err := url.Parse(strings.TrimSpace(firstUpstream)); err == nil {
			if ok, dialErr := upstreamReachable(u, 1500*time.Millisecond); ok {
				log.Printf("[UPSTREAM] %s reachable", redactUpstreamChain(*upstream))
			} else {
				log.Printf("[UPSTREAM] %s is NOT reachable (%v).", redactUpstreamChain(*upstream), dialErr)
				log.Printf("[UPSTREAM] Listening anyway and failing closed: every dial is refused until WARP is back, so no request can go direct and the real IP stays hidden.")
				log.Printf("[UPSTREAM] WARP drops its tunnel on a network change (wifi/ethernet) and usually returns within a minute. Fix now: warp-cli mode proxy && warp-cli connect")
				go func() {
					for {
						time.Sleep(5 * time.Second)
						if ok, err := upstreamReachable(u, 1500*time.Millisecond); ok {
							log.Printf("[UPSTREAM] %s is reachable again; dials resume", redactUpstreamChain(*upstream))
							return
						} else {
							log.Printf("[UPSTREAM] %s went away (%v); failing closed until it returns", redactUpstreamChain(*upstream), err)
						}
					}
				}()
			}
		}
	}
	proxy := NewProxyServer(resolver, *upstream, *cacheDir, *quiet, *port, adminToken, *serial, *uuid, *model, *manufacturer, *ua, *glVendor, *glRenderer, *maxTextureSize, *referer)
	proxy.hopIdxPath = hopIndexPath(*cacheDir)
	proxy.loadHopIndex()
	go func() {
		for {
			time.Sleep(10 * time.Second)
			proxy.saveHopIndex()
			if proxy.ticks++; proxy.ticks%6 == 0 {
				h, m := atomic.LoadUint64(&proxy.cacheHits), atomic.LoadUint64(&proxy.cacheMisses)
				if h+m > 0 {
					log.Printf("[CACHE] %d hits, %d misses (%.0f%% served from disk)", h, m, 100.0*float64(h)/float64(h+m))
				}
			}
		}
	}()
	defer proxy.saveHopIndex()
	gcLimitMb := int64(384)
	if envLimit := os.Getenv("DOFUS_GC_MEMORY_LIMIT_MB"); envLimit != "" {
		if v, err := strconv.ParseInt(strings.TrimSpace(envLimit), 10, 64); err == nil && v > 0 {
			gcLimitMb = v
		}
	}
	debug.SetMemoryLimit(gcLimitMb << 20)

	if cdn := strings.TrimSpace(*cdnProxy); cdn != "" {
		if pool := parseUpstreamList(cdn); len(pool) > 0 {
			proxy.client = newAssetClient(pool, proxy.resolver)
			if len(pool) == 1 {
				log.Printf("[UPSTREAM] asset downloads use their own egress: %s", pool[0].Redacted())
			} else {
				log.Printf("[UPSTREAM] asset downloads spread over %d egresses: %s ...", len(pool), pool[0].Redacted())
			}
		} else {
			log.Printf("[UPSTREAM] -cdn-upstream %q is not a usable proxy URL; ignoring it", redactUpstreamChain(cdn))
		}
	}
	if trimmed := strings.TrimSpace(*exitProxy); trimmed != "" {
		if proxy.exitURL = parseUpstreamProxy(trimmed); proxy.exitURL == nil {
			log.Printf("[UPSTREAM] -exit-proxy %q is not a usable proxy URL; ignoring it", redactUpstreamChain(trimmed))
		} else {
			proxy.validateExitAtStartup()
		}
	}
	proxy.allowDirect = *allowDirect
	if *allowDirect {
		log.Printf("[UPSTREAM] -allow-direct is ON: if the tunnel dies, traffic will go direct and Ankama will see this machine's real IP.")
	}
	proxy.prefetch = *prefetchNeighbours
	proxy.prefetchRadius = max(*prefetchRadius, 1)
	proxy.prefetchTilesDepth = max(*prefetchTilesDepth, 0)
	proxy.prefetchWorkers = min(max(*prefetchWorkers, 1), 16)
	proxy.prefetchPool = NewPrefetchPool(proxy.prefetchWorkers, prefetchQueueSize, 8, func(ctx context.Context, j Job) {
		proxy.processPrefetchJob(ctx, j)
	})
	if proxy.prefetch && proxy.cacheDir != "" {
		log.Printf("[PREFETCH] Neighbour prefetch enabled (radius=%d tiles-depth=%d workers=%d)",
			proxy.prefetchRadius, proxy.prefetchTilesDepth, proxy.prefetchWorkers)
	}

	runCtx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if *precacheSpec != "" {
		if *assetsURL == "" {
			log.Printf("[PRECACHE] -precache-maps set without -assets-url; skipping")
		} else {
			go proxy.precacheMaps(runCtx, *assetsURL, *precacheSpec, *precacheWorkers)
		}
	}
	if *modsDir == "" && *cacheDir != "" {
		*modsDir = filepath.Join(*cacheDir, "mods")
	}
	if proxy.modsDir = *modsDir; *modsDir != "" {
		proxy.loadModsIfChanged()
	}
	if *crawlSpec != "" {
		if *assetsURL == "" {
			log.Printf("[CRAWL] -crawl set without -assets-url; skipping")
		} else {
			var seeds []int64
			for _, part := range strings.Split(*crawlSpec, ",") {
				if part = strings.TrimSpace(part); part == "" {
					continue
				}
				var lo, hi int64
				if lStr, hStr, ok := strings.Cut(part, "-"); ok && lStr != "" {
					l, errL := strconv.ParseInt(strings.TrimSpace(lStr), 10, 64)
					h, errH := strconv.ParseInt(strings.TrimSpace(hStr), 10, 64)
					if errL != nil || errH != nil {
						continue
					}
					lo, hi = l, h
				} else if v, err := strconv.ParseInt(part, 10, 64); err == nil {
					lo, hi = v, v
				}
				if lo < 1 {
					continue
				}
				hi = min(max(hi, lo), 1<<62, lo+4096)
				for id := lo; id <= hi; id++ {
					seeds = append(seeds, id)
					if len(seeds) >= 4096 {
						break
					}
				}
				if len(seeds) >= 4096 {
					break
				}
			}
			if len(seeds) > 0 {
				go proxy.runMapCrawler(runCtx, *assetsURL, seeds, *crawlMax, *crawlRate, *crawlTiles)
			} else {
			log.Printf("[CRAWL] no valid seeds parsed from %q", *crawlSpec)
		}
	}
	}

	server := &http.Server{
		Addr:              net.JoinHostPort(*host, strconv.Itoa(*port)),
		Handler:           proxy,
		ReadHeaderTimeout: 30 * time.Second,
		IdleTimeout:       300 * time.Second,
		MaxHeaderBytes:    1 << 20,
	}
	go func() {
		log.Printf("[READY] Listening on http://%s:%d (Model: %s) ...", *host, *port, *model)
		if err := server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("[FATAL] Proxy server failed: %v", err)
		}
	}()
	<-runCtx.Done()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := server.Shutdown(ctx); err != nil {
		log.Printf("[PROXY] server shutdown: %v", err)
	}
}
