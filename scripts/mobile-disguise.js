(function() {
    'use strict';
    if (typeof window === 'undefined') return;

    // This file is the single source of truth for the in-client agent. The two copies
    // that used to sit beside it (desktop/client/www/js and client/www/js) are gone:
    // no page loads them any more, and every page that did was running a different
    // program than the one in scripts/.
    //
    // It also runs once per page load now, and that is the point. It used to run
    // twice: the WebView2 host injects it before the document is created, and
    // standalone.html pulled in the same file a second time with a <script src> tag.
    // The symptom was one log line, repeated, that nobody read:
    //     [FarmBot] Bound to connection manager.
    //     [x2] [FarmBot] Bound to connection manager.
    // Two FarmBot.init() calls meant two waitForConnection timers, and each of them
    // bound dofus.connectionManager, so two bots drove one HUD: double tick loops,
    // double packets, and a HUD that reported whichever copy spoke last. The tag is
    // removed, and this guard stays because a transport can be re-added by accident
    // and the second copy must be a no-op instead of a second bot.
    if (window.__DofusFarmAgentLoaded) {
        try { console.log('[AgentBridge] already loaded; skipping duplicate execution'); } catch (e) {}
        return;
    }
    window.__DofusFarmAgentLoaded = true;

    // One page build string for every reader and both fallbacks. Bump it whenever the
    // injected page changes: a client that was not fully restarted keeps the previous
    // script, and a recorded observation is how that becomes visible instead of looking
    // like a fix that does not work.
    //
    // 2026-11-11a: door-first direction navigation, `_agentWalkBeside` for a cell the
    // client's own adjacency form refuses, and the `door_step_off` marker. Unverified on
    // a live client -- the injected script is replaced only by a full app restart, so a
    // session reporting 2026-11-10a is still running the previous page.
    const AGENT_BUILD = '2026-12-03a';
    window.__agentObservationEpoch = Array.from(
        window.crypto.getRandomValues(new Uint32Array(4)), n => n.toString(16)).join('-');
    window.__agentEvidenceSequence = 0;
    let _agentSnapshotSequence = 0;
    const _agentInstallEvidence = function () {
        window.__agentEvidenceLog = [];
        ['__agentLastNav', '__agentLastTalk', '__agentLastFight'].forEach(function (name) {
            let current = null;
            Object.defineProperty(window, name, {
                configurable: true,
                get: function () { return current; },
                set: function (value) {
                    if (!value || typeof value !== 'object') { current = value; return; }
                    current = Object.assign({}, value, {
                        source_epoch: window.__agentObservationEpoch,
                        source_sequence: ++window.__agentEvidenceSequence
                    });
                    const event = Object.assign({ channel: name }, current);
                    window.__agentEvidenceLog.push(event);
                    if (window.__agentEvidenceLog.length > 64) window.__agentEvidenceLog.shift();
                }
            });
        });
    };
    _agentInstallEvidence();

    // The client's inactivity countdown lives in ONE object -- the tracker whose
    // `_checkActivity` warns at 5 min idle and then calls
    // `dofus.disconnect("INACTIVITY")` at 10 (both thresholds read off the served
    // bundle). Flipping its `lastActivityTime` through its own `recordActivity()` is
    // the whole keep-alive: no invented packet, nothing new on the wire beyond the
    // `BasicPingMessage` the client already sends for a live player, no change to the
    // egress/session pin.
    //
    // It is NOT `connectionManager.recordActivity()`. In this build the connection
    // manager and tracker are internal webpack bundles, and the tracker singleton is
    // imported only as a module-local (`d`, `p`, `U`) by the tap, chat and fight
    // modules -- so that lookup resolved to undefined and every mark silently did
    // nothing. That is why a run with the bot plainly driving still died of
    // inactivity. Rather than guess a name, find the object by the shape only it has
    // and publish where it was found, so a client update that moves it shows up in the
    // log as `present:false` instead of another silent no-op.
    // The tracker is module-private and unreachable: a depth-3 walk of `dofus` and
    // `gui` on a live client found no object carrying `recordActivity`, and this
    // bundle exposes no module registry to ask for it. It does hand itself to the
    // global timer, though -- its own `_start` reads
    //     this.activityInterval = window.setInterval(function (e) { e._checkActivity() }, d, this)
    // so the third argument IS the object that counts idleness. Wrapping setInterval
    // once, before the game boots, captures it by observation rather than by guessing
    // a name; the keep-alive then calls that same object's own `recordActivity()`, the
    // method the client's tap handler and chat box already call.
    (function () {
        try {
            const rawSetInterval = window.setInterval;
            window.setInterval = function () {
                for (let a = 2; a < arguments.length; a++) {
                    const cand = arguments[a];
                    try {
                        if (cand && typeof cand.recordActivity === 'function'
                            && typeof cand._checkActivity === 'function'
                            && cand.lastActivityTime !== undefined) {
                            window.__agentActivityTimerOwner = cand;
                        }
                    } catch (eShape) { /* a getter that throws is not the tracker */ }
                }
                return rawSetInterval.apply(window, arguments);
            };
        } catch (e) {}
    })();

    let _activityTracker = null;
    function _isActivityTracker(o) {
        return !!o && typeof o.recordActivity === 'function'
            && typeof o.isActiveSince === 'function';
    }
    window.__agentActivityTracker = function () {
        if (_activityTracker) return _activityTracker;
        const captured = window.__agentActivityTimerOwner;
        if (_isActivityTracker(captured)) {
            _activityTracker = { target: captured, via: 'setInterval-owner' };
            return _activityTracker;
        }
        if (_isActivityTracker(window.dofus && window.dofus.connectionManager)) {
            _activityTracker = { target: window.dofus.connectionManager, via: 'connectionManager' };
            return _activityTracker;
        }
        const roots = [['dofus', window.dofus], ['gui', window.gui]];
        for (let r = 0; r < roots.length; r++) {
            const owner = roots[r][1];
            if (!owner) continue;
            for (const k in owner) {
                let v = null;
                try { v = owner[k]; } catch (eProp) { continue; }
                if (_isActivityTracker(v)) {
                    _activityTracker = { target: v, via: roots[r][0] + '.' + k };
                    return _activityTracker;
                }
            }
        }
        return null;
    };

    window.__agentMarkActivity = function (source) {
        const rec = window.__agentActivity || (window.__agentActivity =
            { marks: 0, failed: 0, last_ts: 0, present: false, via: null });
        try {
            const found = window.__agentActivityTracker();
            if (found) {
                found.target.recordActivity();
                rec.marks += 1;
                rec.last_ts = Date.now();
                rec.last_source = source || 'unknown';
                rec.via = found.via;
                rec.present = true;
                return true;
            }
            rec.present = false;
            rec.failed += 1;
        } catch (e) {
            rec.failed += 1;
        }
        return false;
    };

    // Is this client actually in the game world? Cheap identity check used where a
    // missing position is meaningful (the keep-alive must not fire at the login
    // screen). The same shape the snapshot reads: playerData.position.mapId.
    const _agentInWorld = function () {
        try {
            const pd = window.gui && window.gui.playerData;
            const pos = pd && pd.position;
            const mapId = pos && Number(pos.mapId);
            return !!(isFinite(mapId) && mapId > 0);
        } catch (e) {
            return false;
        }
    };

    // The client measures the viewport once, at document creation, and never re-fits
    // its layout afterwards. The host can only re-run the in-world `_resizeUi` path --
    // on the login screen that call throws and can leave a half-applied boot, so it is
    // deliberately skipped (WebView2ClientForm.OnNavigationCompleted). Measured live
    // 2026-10-27: the panel tiled four 1024x640 windows into a 2x2 grid, and the two
    // that had not reached the world kept their old layout inside a 665x311 window --
    // a black band under a squashed login screen, and an instance that never got past
    // "attempt 1/5". Reloading at the settled size fixes the layout *and* re-runs the
    // guest login that had wedged, which is exactly what the player does by hand. So
    // do that here, but only while there is no character: a reload in-world would be
    // a self-inflicted disconnect, and the game re-fits itself once it is running.
    (function () {
        const boot = { w: window.innerWidth | 0, h: window.innerHeight | 0 };
        let timer = null;

        window.__agentGeometryBoot = boot;

        // Anything the page cannot read is treated as "in world": the reload is a
        // recovery, and a recovery that drops a live session is worse than no recovery.
        function _inWorld() {
            try {
                const pd = window.gui && window.gui.playerData;
                const chId = (pd && pd.characterBaseInformations && pd.characterBaseInformations.id)
                    || (pd && pd.characters && pd.characters.controlledCharacterId)
                    || (pd && pd.id)
                    || (pd && pd.character && pd.character.id);
                return !!(chId != null);
            } catch (e) { return true; }
        }

        function _now() { return { w: window.innerWidth | 0, h: window.innerHeight | 0 }; }

        // 8% is not a hairline: the auto-zoom rewrites innerWidth/innerHeight on every
        // resize, so a threshold that is too tight reloads the page for a rounding
        // difference, and one that is too loose leaves the band the player can see.
        function _drifted(v) {
            if (!boot.w || !boot.h) return false;
            return Math.abs(v.w - boot.w) / boot.w >= 0.08 || Math.abs(v.h - boot.h) / boot.h >= 0.08;
        }

        function _budget() {
            const cut = Date.now() - 120000, kept = [];
            try {
                const rows = JSON.parse(sessionStorage.getItem('dfGeomReloads') || '[]');
                for (let i = 0; i < rows.length; i++) if (rows[i] > cut) kept.push(rows[i]);
            } catch (e) {}
            return kept;
        }

        window.__agentGeometry = function () {
            const v = _now();
            return { boot: { w: boot.w, h: boot.h }, now: v, dpr: window.devicePixelRatio || 1,
                     drifted: _drifted(v), in_world: _inWorld(), pending: !!timer,
                     reloads_last_2min: _budget().length };
        };

        // A resize is not the only way the two sizes can diverge. Instance 1 booted
        // at 1280x1398 and settled at 1392x720 without ever firing a resize event, so
        // the login screen stayed laid out for a portrait viewport it no longer had.
        // Recovery therefore also runs on the first observation and once after the
        // boot animation has had time to settle. All paths share the same budget.
        function _recover(reason, delay) {
            try {
                if (timer) {
                    if (reason !== 'resize') return false;
                    clearTimeout(timer);
                    timer = null;
                }
                if (!_drifted(_now()) || _inWorld()) return false;
                timer = setTimeout(function () {
                    timer = null;
                    const v = _now();
                    if (!_drifted(v) || _inWorld()) return;
                    const kept = _budget();
                    if (kept.length >= 2) return;
                    kept.push(Date.now());
                    try { sessionStorage.setItem('dfGeomReloads', JSON.stringify(kept)); } catch (e) {}
                    console.log('[AGENT] viewport changed before the world was reached ('
                        + boot.w + 'x' + boot.h + ' -> ' + v.w + 'x' + v.h
                        + '); reloading so the client lays out for the new size [' + reason + ']');
                    try { if (window.__agentMarkActivity) window.__agentMarkActivity('geometry'); } catch (e) {}
                    location.reload();
                }, Math.max(0, delay || 0));
                return true;
            } catch (e) { return false; }
        }

        window.__agentGeometryRecover = function (reason) {
            return _recover(reason || 'manual', 0);
        };

        window.addEventListener('resize', function () {
            // A tile or a drag fires `resize` continuously; one reload per settle.
            _recover('resize', 1500);
        }, true);
        window.addEventListener('pageshow', function () { _recover('pageshow', 0); });
        window.addEventListener('orientationchange', function () {
            _recover('orientation', 0);
        });
        try {
            setTimeout(function () { _recover('startup', 0); }, 2500);
        } catch (e) {}
    })();

    // The login client's fatal-boot path calls window.alert("Server busy") and then
    // waits 30 s before reloading. That modal blocks the page thread, so the config
    // retry cannot run and the window stays black until someone clicks OK. The relay
    // now fails over off a dead login egress; suppress only that exact dialog so its
    // own reload can reach the new pin. A real outage still shows the alert after a
    // small bounded number of retries.
    (function () {
        if (window.__dofusFarmBootAlertGuard) return;
        window.__dofusFarmBootAlertGuard = true;
        const nativeAlert = window.alert;
        const maxRetries = 3;

        function recent() {
            const cut = Date.now() - 120000, kept = [];
            try {
                const rows = JSON.parse(sessionStorage.getItem('dfBusyReloads') || '[]');
                for (let i = 0; i < rows.length; i++) {
                    if (rows[i] > cut) kept.push(rows[i]);
                }
            } catch (e) {}
            return kept;
        }

        window.alert = function (message) {
            const text = String(message == null ? '' : message);
            if (!/^\s*server busy\s*$/i.test(text)) {
                return nativeAlert.apply(window, arguments);
            }
            const kept = recent();
            if (kept.length >= maxRetries) {
                console.error('[AgentGuard] Server busy persisted through ' + kept.length
                    + ' retries; letting the client show its alert');
                return nativeAlert.apply(window, arguments);
            }
            kept.push(Date.now());
            try { sessionStorage.setItem('dfBusyReloads', JSON.stringify(kept)); } catch (e) {}
            console.warn('[AgentGuard] suppressed Server busy fatal-boot alert; reloading after the relay failover');
            try { window.__agentMarkActivity('boot-retry'); } catch (e) {}
            setTimeout(function () {
                try { location.reload(); } catch (e) {}
            }, 1500);
            return undefined;
        };
    })();

    // The login page fetches config.json exactly once, and its XHR treats every non-200
    // -- including status 0 from a socket that died -- as fatal: it shows "Server busy"
    // and reloads the whole app. The relay now moves the session egress before the first
    // byte is delivered, but a request already in flight when that happens still sees the
    // dead socket. Retrying this one GET turns a broken login into a slow one. Only the
    // config file is retried: every other request in the game has its own retry semantics
    // that a blind replay could break.
    (function () {
        const proto = window.XMLHttpRequest && window.XMLHttpRequest.prototype;
        if (!proto || proto.__dofusFarmConfigRetry) return;
        const rawOpen = proto.open;
        const rawSend = proto.send;
        const configName = /(?:^|\/)config\.json(?:\?|$)/;
        const maxRetries = 2;
        proto.open = function (method, url) {
            const retryable = String(method || '').toUpperCase() === 'GET' &&
                configName.test(String(url || ''));
            this.__dofusFarmRetry = retryable ? { method: method, url: url, attempt: 0 } : null;
            return rawOpen.apply(this, arguments);
        };
        proto.send = function (body) {
            const state = this.__dofusFarmRetry;
            if (!state) return rawSend.apply(this, arguments);
            const xhr = this;
            const gameHandler = xhr.onreadystatechange;
            const deliver = function (ev) {
                if (xhr.readyState !== 4) {
                    if (gameHandler) return gameHandler.call(xhr, ev);
                    return;
                }
                let status = 0;
                try { status = Number(xhr.status) || 0; } catch (e) {}
                if ((status === 0 || status >= 500) && state.attempt < maxRetries) {
                    state.attempt += 1;
                    setTimeout(function () {
                        try {
                            // The native open: the patched one would reset the retry count.
                            rawOpen.call(xhr, state.method, state.url, true);
                            xhr.onreadystatechange = deliver;
                            rawSend.call(xhr, body);
                        } catch (e) {
                            if (gameHandler) gameHandler.call(xhr, ev);
                        }
                    }, 500 * state.attempt);
                    return;
                }
                if (gameHandler) gameHandler.call(xhr, ev);
            };
            xhr.onreadystatechange = deliver;
            return rawSend.apply(this, arguments);
        };
        proto.__dofusFarmConfigRetry = true;
    })();

    function cfg(val, fallback) {
        return (!val || val.indexOf('__' + 'DEVICE_') === 0) ? fallback : val;
    }
    function deriveFromPort(mult, prefix, fallback) {
        try {
            const p = (typeof location !== 'undefined' && location.port) ? parseInt(location.port, 10) : 0;
            if (p > 0) return prefix + ((p * mult) >>> 0).toString(16).padStart(8, '0');
        } catch (e) {}
        return fallback;
    }

    const MOBILE_UA = cfg('__DEVICE_UA__', 'Mozilla/5.0 (Linux; Android 10; SM-A515F Build/QP1A.190711.020) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/112.0.5615.137 Mobile Safari/537.36').replace(/;\s*wv/i, '').replace(/Version\/[0-9.]+\s*/i, '');
    const MOBILE_APP_VERSION = MOBILE_UA.replace(/^Mozilla\//, '');
    const MOBILE_PLATFORM = 'Linux armv8l';
    const _deviceModel = cfg('__DEVICE_MODEL__', 'SM-A515F');
    const _deviceManufacturer = cfg('__DEVICE_MANUFACTURER__', 'samsung');
    const GL_VENDOR = cfg('__DEVICE_GL_VENDOR__', 'ARM');
    const GL_RENDERER = cfg('__DEVICE_GL_RENDERER__', 'Mali-G72 MP3');
    const MAX_TEX_SIZE = parseInt(cfg('__DEVICE_MAX_TEXTURE_SIZE__', '8192'), 10) || 8192;
    const _deviceUuid = cfg('__DEVICE_UUID__', '') || (window.device && window.device.uuid) || deriveFromPort(2654435761, 'ca8ea76b', 'ca8ea76b0fe32f85');
    const _deviceSerial = cfg('__DEVICE_SERIAL__', '') || (window.device && window.device.serial) || deriveFromPort(1103515245, 'R58M', 'R58M45F41EFD').toUpperCase();

    const _osVer = (MOBILE_UA.match(/Android\s+([0-9.]+)/) || [0, '10'])[1];
    const _fullVer = (MOBILE_UA.match(/Chrome\/([0-9.]+)/) || [0, '83.0.4103.106'])[1];
    const _majorVer = _fullVer.split('.')[0];

    function applyDevProps(dev) {
        if (!dev) return;
        dev.model = _deviceModel; dev.manufacturer = _deviceManufacturer; dev.isVirtual = false;
        dev.platform = 'Android'; dev.version = _osVer; dev.uuid = _deviceUuid; dev.serial = _deviceSerial;
    }

    try {
        if (navigator.platform === MOBILE_PLATFORM && navigator.userAgent === MOBILE_UA) {
            if (window.device) applyDevProps(window.device);
            return;
        }
    } catch (e) {}

    const nativeToString = Function.prototype.toString;
    const hookedFunctions = new WeakMap(), disguisedFrames = new WeakSet(), wrappedGlProtos = new WeakSet();

    function makeNative(fn, name) {
        if (typeof fn !== 'function') return fn;
        const fnName = name || fn.name || '';
        const nativeFn = ({ [fnName](...args) { return fn.apply(this, args); } })[fnName];
        try { Object.defineProperty(nativeFn, 'length', { value: fn.length, configurable: true }); } catch (e) {}
        hookedFunctions.set(nativeFn, 'function ' + fnName + '() { [native code] }');
        return nativeFn;
    }

    const customToString = makeNative(function toString() {
        return (typeof this === 'function' && hookedFunctions.has(this)) ? hookedFunctions.get(this) : nativeToString.apply(this, arguments);
    }, 'toString');
    Function.prototype.toString = customToString;

    const _instanceHash = (function() {
                const seed = _deviceSerial +     + _deviceUuid +     + _deviceModel;
        let h = 2166136261;
        for (let i = 0; i < seed.length; i++) h = Math.imul(h ^ seed.charCodeAt(i), 16777619);
        return h >>> 0;
    })();
    const _fakeLocalIp = '100.' + (64 + (_instanceHash % 64)) + '.' + (((_instanceHash >>> 6) % 254) + 1) + '.' + (((_instanceHash >>> 14) % 253) + 2);
    const _hwSpecs = (function() {
        const m = (_deviceModel || '').toUpperCase();
        if (/SM-G998|PIXEL 6|LE2123|XQ-BC52|I005D/.test(m)) return { cores: 8, ram: 8 };
        if (m.indexOf('SM-T510') !== -1) return { cores: 8, ram: 3 };
        return /PIXEL 4A|SM-T860|M2007|JOYEUSE|NOTE 9/.test(m) ? { cores: 8, ram: 6 } : { cores: 8, ram: 4 };
    })();

    const _VIEWPORT_DIMS = new Int32Array([MAX_TEX_SIZE, MAX_TEX_SIZE]);
    const _LINE_WIDTH_RANGE = new Float32Array([1, 7]);
    const _POINT_SIZE_RANGE = new Float32Array([1, 1024]);

    function defineProp(obj, prop, valueOrGetter) {
        try {
            let target = obj, brandCheck = null;
            if (obj === navigator && typeof Navigator !== 'undefined' && Navigator.prototype) { target = Navigator.prototype; brandCheck = Navigator; }
            else if (typeof Screen !== 'undefined' && obj === window.screen && Screen.prototype) { target = Screen.prototype; brandCheck = Screen; }
            else if (obj === window && typeof Window !== 'undefined' && Window.prototype) { target = Window.prototype; brandCheck = Window; }
            if (target !== obj) { try { delete obj[prop]; } catch (e) {} }
            const isFn = typeof valueOrGetter === 'function';
            Object.defineProperty(target, prop, {
                get: makeNative(function() {
                    if (brandCheck && !(this instanceof brandCheck)) throw new TypeError('Illegal invocation');
                    return isFn ? valueOrGetter.call(this) : valueOrGetter;
                }, 'get ' + prop),
                configurable: true, enumerable: true
            });
        } catch (e) {}
    }

    function defineGetters(target, map) {
        for (const k in map) {
            if (Object.prototype.hasOwnProperty.call(map, k)) {
                (function(prop, fn) {
                    try { Object.defineProperty(target, prop, { get: makeNative(fn, 'get ' + prop), configurable: true, enumerable: true }); } catch (e) {}
                })(k, map[k]);
            }
        }
    }

    // 1. Timezone coherence (Africa/Casablanca)
    try {
        if (typeof Intl !== 'undefined' && Intl.DateTimeFormat && Intl.DateTimeFormat.prototype) {
            const origResolved = Intl.DateTimeFormat.prototype.resolvedOptions;
            Intl.DateTimeFormat.prototype.resolvedOptions = makeNative(function resolvedOptions() {
                const res = origResolved.apply(this, arguments);
                try { res.timeZone = 'Africa/Casablanca'; } catch (e) {}
                return res;
            }, 'resolvedOptions');
        }
    } catch (e) {}

    // 2. Alert & Dialogs - Untouched native browser implementations

    // 3 & 5. Navigator, PluginArray, NetworkInformation & BatteryManager
    const falseNative = makeNative(function dispatchEvent() { return false; }, 'dispatchEvent');
    function makeEmptyCollection(Ctor, tagName, withRefresh) {
        const obj = Object.create((typeof Ctor !== 'undefined' && Ctor.prototype) ? Ctor.prototype : Object.prototype);
        Object.defineProperty(obj, 'length', { value: 0, writable: false, enumerable: false, configurable: true });
        obj.item = makeNative(function item() { return null; }, 'item');
        obj.namedItem = makeNative(function namedItem() { return null; }, 'namedItem');
        if (withRefresh) obj.refresh = makeNative(function refresh() {}, 'refresh');
        if (typeof Symbol !== 'undefined' && Symbol.toStringTag) { try { Object.defineProperty(obj, Symbol.toStringTag, { value: tagName, configurable: true }); } catch (e) {} }
        return obj;
    }

    let emptyPluginArray, emptyMimeTypeArray, connectionObj;
    try {
        emptyPluginArray = makeEmptyCollection(typeof PluginArray !== 'undefined' ? PluginArray : undefined, 'PluginArray', true);
        emptyMimeTypeArray = makeEmptyCollection(typeof MimeTypeArray !== 'undefined' ? MimeTypeArray : undefined, 'MimeTypeArray', false);
    } catch (e) {}

    try {
        connectionObj = Object.create((typeof NetworkInformation !== 'undefined' && NetworkInformation.prototype) ? NetworkInformation.prototype : ((typeof EventTarget !== 'undefined' && EventTarget.prototype) ? EventTarget.prototype : Object.prototype));
        connectionObj.effectiveType = '4g'; connectionObj.type = 'cellular'; connectionObj.saveData = false; connectionObj.onchange = null;
        if (!('addEventListener' in connectionObj)) {
            connectionObj.addEventListener = makeNative(function addEventListener() {}, 'addEventListener');
            connectionObj.removeEventListener = makeNative(function removeEventListener() {}, 'removeEventListener');
            connectionObj.dispatchEvent = falseNative;
        }
        if (typeof Symbol !== 'undefined' && Symbol.toStringTag) { try { Object.defineProperty(connectionObj, Symbol.toStringTag, { value: 'NetworkInformation', configurable: true }); } catch (e) {} }
        const baseRtt = 40 + (_instanceHash % 25), baseDownlink = 12.0 + ((_instanceHash >>> 4) % 80) * 0.1;
        defineGetters(connectionObj, {
            rtt: function() { return baseRtt + Math.floor((Math.random() - 0.5) * 6); },
            downlink: function() { return +(baseDownlink + (Math.random() - 0.5) * 1.2).toFixed(1); }
        });
    } catch (e) {}

    const battStartTime = Date.now(), initialBattPct = 72 + (_instanceHash % 23);
    const battProto = (typeof BatteryManager !== 'undefined' && BatteryManager.prototype) ? BatteryManager.prototype : Object.create((typeof EventTarget !== 'undefined' && EventTarget.prototype) ? EventTarget.prototype : Object.prototype);
    const fakeBattery = Object.create(battProto);
    function getLazyBatteryLevel() { return Math.max(20, initialBattPct - Math.floor((Date.now() - battStartTime) / 360000)) / 100; }
    defineGetters(battProto, {
        charging: function() { return false; },
        chargingTime: function() { return Infinity; },
        dischargingTime: function() { return Math.round(getLazyBatteryLevel() * 14400); },
        level: getLazyBatteryLevel
    });

    // Version resolution, most trustworthy first. There is deliberately no
    // hardcoded constant at the end: the client version changes with every
    // bundle update, and announcing a stale one is worse than announcing none.
    //
    //   1. what the client itself already knows (loader, Config, buildVersion)
    //   2. what the host injected (it resolves from the installed bundle, or from
    //      client-version.ini if the user pinned one)
    //   3. nothing - the fields are left alone so the client keeps its own
    const _injected = {
        app: cfg('__DEVICE_APP_VERSION__', ''),
        code: cfg('__DEVICE_VERSION_CODE__', ''),
        build: cfg('__DEVICE_BUILD_VERSION__', '')
    };
    let _appVersion = (window.appInfo && window.appInfo.version) || _injected.app || null;
    const _versionCode = (window.appInfo && window.appInfo.versionCode) || _injected.code || null;
    let _buildVersion = window.buildVersion || _injected.build || null;
    if (!_appVersion) {
        try {
            const _cfgObj = window.Config || {};
            _appVersion = _cfgObj.appVersion || _cfgObj.version || null;
        } catch (e) {}
    }
    if (!_buildVersion) {
        try {
            const _m = document.querySelector && document.querySelector('meta[name="build-version"]');
            if (_m && _m.content) _buildVersion = _m.content;
        } catch (e) {}
    }

    const FROZEN_LANGUAGES = Object.freeze ? Object.freeze(['fr-FR', 'fr', 'en-US', 'en']) : ['fr-FR', 'fr', 'en-US', 'en'];
    // Photino uses native mouse/touch input. Forcing a touch-only surface there
    // makes the vendor client ignore ordinary mouse coordinates and handlers.
    const nativeInput = window.__DOFUS_INPUT_MODE === 'native';
    const navOverrides = {
        platform: MOBILE_PLATFORM, userAgent: MOBILE_UA, appVersion: MOBILE_APP_VERSION,
        maxTouchPoints: nativeInput ? undefined : 5, hardwareConcurrency: _hwSpecs.cores, deviceMemory: _hwSpecs.ram,
        vendor: 'Google Inc.', webdriver: false, pdfViewerEnabled: false, language: 'fr-FR', languages: FROZEN_LANGUAGES,
        onLine: true, plugins: emptyPluginArray, mimeTypes: emptyMimeTypeArray,
        connection: connectionObj, mozConnection: connectionObj, webkitConnection: connectionObj, battery: fakeBattery,
        appInfo: { build: _appVersion, version: _appVersion, identifier: 'com.ankama.dofustouch', versionCode: _versionCode }
    };
    for (const nk in navOverrides) { if (navOverrides[nk] !== undefined) defineProp(navigator, nk, navOverrides[nk]); }
    try {
        window.appInfo = window.appInfo || { identifier: 'com.ankama.dofustouch' };
        // Only fill what is known: writing null would erase the client's own
        // value and the page would then have no version at all.
        if (!window.appInfo.version && _appVersion) window.appInfo.version = _appVersion;
        if (!window.appInfo.build && _appVersion) window.appInfo.build = _appVersion;
        if (!window.appInfo.versionCode && _versionCode) window.appInfo.versionCode = _versionCode;
        if (!window.buildVersion && _buildVersion) window.buildVersion = _buildVersion;
    } catch (e) {}

    try {
        if (typeof Navigator !== 'undefined' && Navigator.prototype) {
            Navigator.prototype.vibrate = makeNative(function vibrate() { return true; }, 'vibrate');
            if (navigator !== Navigator.prototype) { try { navigator.vibrate = Navigator.prototype.vibrate; } catch (e) {} }
            Object.defineProperty(Navigator.prototype, 'getBattery', {
                value: makeNative(function getBattery() { return Promise.resolve(fakeBattery); }, 'getBattery'),
                writable: true, enumerable: true, configurable: true
            });
        }
    } catch (e) {}

    const suppressOffline = function(e) { if (e && (e.type === 'offline' || e.type === 'error')) { e.stopImmediatePropagation(); e.preventDefault(); } };
    try { window.addEventListener('offline', suppressOffline, true); document.addEventListener('offline', suppressOffline, true); } catch (e) {}

    if (navigator.userAgentData || window.NavigatorUAData) {
        const uaBrands = [{ brand: 'Android WebView', version: _majorVer }, { brand: 'Chromium', version: _majorVer }, { brand: 'Not(A:Brand', version: '99' }];
        defineProp(navigator, 'userAgentData', {
            brands: uaBrands, mobile: true, platform: 'Android',
            getHighEntropyValues: makeNative(function getHighEntropyValues() {
                return Promise.resolve({ architecture: 'arm', bitness: '64', brands: uaBrands, formFactor: 'mobile', mobile: true, model: _deviceModel, platform: 'Android', platformVersion: _osVer, uaFullVersion: _fullVer });
            }, 'getHighEntropyValues'),
            toJSON: makeNative(function toJSON() { return { brands: uaBrands, mobile: true, platform: 'Android' }; }, 'toJSON')
        });
    }

    // 4. WebGL, WebGL2 & OffscreenCanvas Vendor/Renderer/ASTC/Precision Disguise
    const UNMASKED_VENDOR_WEBGL = 0x9245, UNMASKED_RENDERER_WEBGL = 0x9246;
    const EXT_DEBUG_RENDERER = { UNMASKED_VENDOR_WEBGL: UNMASKED_VENDOR_WEBGL, UNMASKED_RENDERER_WEBGL: UNMASKED_RENDERER_WEBGL };
    const EXT_ASTC = (function() {
        const o = { getSupportedProfiles: makeNative(function getSupportedProfiles() { return ['ldr']; }, 'getSupportedProfiles') };
        const dims = ['4x4', '5x4', '5x5', '6x5', '6x6', '8x5', '8x6', '8x8', '10x5', '10x6', '10x8', '10x10', '12x10', '12x12'];
        for (let i = 0; i < dims.length; i++) { o['COMPRESSED_RGBA_ASTC_' + dims[i] + '_KHR'] = 0x93B0 + i; o['COMPRESSED_SRGB8_ALPHA8_ASTC_' + dims[i] + '_KHR'] = 0x93D0 + i; }
        return o;
    })();
    const DESKTOP_GL_EXT_RX = /s3tc|bptc|rgtc|^webgl_polygon_mode$/i;

    function wrapContext(ctxProto) {
        if (!ctxProto || wrappedGlProtos.has(ctxProto)) return;
        wrappedGlProtos.add(ctxProto);
        const origGetParam = ctxProto.getParameter, origGetExt = ctxProto.getExtension, origGetSup = ctxProto.getSupportedExtensions, origGetPrec = ctxProto.getShaderPrecisionFormat;

        if (origGetParam) {
            ctxProto.getParameter = makeNative(function getParameter(p) {
                if (p === UNMASKED_VENDOR_WEBGL || p === 0x1F00) return GL_VENDOR;
                if (p === UNMASKED_RENDERER_WEBGL || p === 0x1F01) return GL_RENDERER;
                if (p === 0x1F02) return (typeof WebGL2RenderingContext !== 'undefined' && this instanceof WebGL2RenderingContext) ? 'WebGL 2.0 (OpenGL ES 3.0 Chromium)' : 'WebGL 1.0 (OpenGL ES 2.0 Chromium)';
                if (p === 0x8B8C) return (typeof WebGL2RenderingContext !== 'undefined' && this instanceof WebGL2RenderingContext) ? 'WebGL GLSL ES 3.00 (OpenGL ES GLSL ES 3.0 Chromium)' : 'WebGL GLSL ES 1.0 (OpenGL ES GLSL ES 1.0 Chromium)';
                if (p === 0x0D33 || p === 0x851C || p === 0x84E8) return MAX_TEX_SIZE;
                if (p === 0x0D3A) return _VIEWPORT_DIMS;
                if (p === 0x846E) return _LINE_WIDTH_RANGE;
                if (p === 0x846D) return _POINT_SIZE_RANGE;
                if (p === 0x8869 || p === 0x8B4C || p === 0x8872) return 16;
                if (p === 0x8DFB || p === 0x8DFD) return 1024;
                if (p === 0x8DFC) return 30;
                if (p === 0x8B4D) return 96;
                return origGetParam.apply(this, arguments);
            }, 'getParameter');
        }
        if (origGetExt) {
            ctxProto.getExtension = makeNative(function getExtension(name) {
                if (name === 'WEBGL_debug_renderer_info') return EXT_DEBUG_RENDERER;
                if (name === 'WEBGL_compressed_texture_astc') return origGetExt.apply(this, arguments) || EXT_ASTC;
                return (name && DESKTOP_GL_EXT_RX.test(name)) ? null : origGetExt.apply(this, arguments);
            }, 'getExtension');
        }
        if (origGetSup) {
            ctxProto.getSupportedExtensions = makeNative(function getSupportedExtensions() {
                const arr = Array.from(origGetSup.apply(this, arguments) || []).filter(function(ext) { return !ext || !DESKTOP_GL_EXT_RX.test(ext); });
                ['WEBGL_debug_renderer_info', 'KHR_parallel_shader_compile', 'WEBGL_compressed_texture_astc'].forEach(function(r) { if (arr.indexOf(r) === -1) arr.push(r); });
                return arr;
            }, 'getSupportedExtensions');
        }
        if (origGetPrec) {
            ctxProto.getShaderPrecisionFormat = makeNative(function getShaderPrecisionFormat(st, pt) {
                if (pt < 0x8DF0 || pt > 0x8DF5 || (st !== 0x8B30 && st !== 0x8B31)) return null;
                let rMin = 127, rMax = 127, prec = 23;
                if (pt === 0x8DF1 || pt === 0x8DF0) { rMin = 15; rMax = 15; prec = 10; }
                else if (pt === 0x8DF5) { rMin = 31; rMax = 30; prec = 0; }
                else if (pt === 0x8DF4) { rMin = 15; rMax = 14; prec = 0; }
                else if (pt === 0x8DF3) { rMin = 7; rMax = 6; prec = 0; }
                let t = null;
                try { t = origGetPrec.call(this, st, pt); } catch (e) {}
                if (!t) t = Object.create((typeof WebGLShaderPrecisionFormat !== 'undefined' && WebGLShaderPrecisionFormat.prototype) ? WebGLShaderPrecisionFormat.prototype : Object.prototype);
                try { Object.defineProperties(t, { rangeMin: { value: rMin, configurable: true, enumerable: true }, rangeMax: { value: rMax, configurable: true, enumerable: true }, precision: { value: prec, configurable: true, enumerable: true } }); } catch (e) {}
                return t;
            }, 'getShaderPrecisionFormat');
        }
    }

    if (window.WebGLRenderingContext) wrapContext(WebGLRenderingContext.prototype);
    if (window.WebGL2RenderingContext) wrapContext(WebGL2RenderingContext.prototype);
    if (typeof OffscreenCanvas !== 'undefined' && OffscreenCanvas.prototype && OffscreenCanvas.prototype.getContext) {
        const origOffscreenGetContext = OffscreenCanvas.prototype.getContext;
        OffscreenCanvas.prototype.getContext = makeNative(function getContext(type) {
            const ctx = origOffscreenGetContext.apply(this, arguments);
            if (ctx && (type === 'webgl' || type === 'webgl2' || type === 'experimental-webgl')) wrapContext(Object.getPrototypeOf(ctx));
            return ctx;
        }, 'getContext');
    }

    // 6. Coherent Touch & PointerEvent Disguise
    try {
        // Do not fabricate ontouchstart handlers on desktop browsers.
        // Setting window.ontouchstart makes 'ontouchstart' in window true,
        // which tricks the game's input layer (script.js getPosition) into
        // reading e.touches from mouse events. Mouse events have no touches,
        // so every click falls back to the last cached position and all
        // clicks land on the same point.
        // WebKitGTK on desktop may expose ontouchstart natively even without
        // a touchscreen, so delete it outright to guarantee
        // 'ontouchstart' in window is false and the game uses e.clientX/Y.
        // If the property lives on Window.prototype (inherited), delete from
        // there too. If delete fails (non-configurable), the game's
        // getPosition will still see a touch-capable browser -- in that case
        // the game itself needs the fix, not our shim.
        try {
            if ('ontouchstart' in window) {
                delete window.ontouchstart;
                delete window.ontouchend;
                delete window.ontouchmove;
                delete window.ontouchcancel;
            }
            if ('ontouchstart' in window && typeof Window !== 'undefined' && Window.prototype) {
                delete Window.prototype.ontouchstart;
                delete Window.prototype.ontouchend;
                delete Window.prototype.ontouchmove;
                delete Window.prototype.ontouchcancel;
            }
        } catch (e) {}
        // Fallback: if ontouchstart could not be removed (non-configurable on
        // some WebKitGTK builds), the game's getPosition still takes the touch
        // path and reads e.touches from mouse events. Mouse events have no
        // touches, so every click falls back to the cached (0,0) position and
        // all clicks land on the same point. Synthesize touches from mouse
        // coordinates so the touch path reads the correct clientX/Y.
        try {
            if (window.MouseEvent && !window.MouseEvent.prototype.__dfTouchPatched) {
                Object.defineProperty(window.MouseEvent.prototype, 'touches', {
                    get: function () {
                        return [{ clientX: this.clientX, clientY: this.clientY }];
                    },
                    configurable: true,
                    enumerable: true,
                });
                Object.defineProperty(window.MouseEvent.prototype, 'targetTouches', {
                    get: function () {
                        return [{ clientX: this.clientX, clientY: this.clientY }];
                    },
                    configurable: true,
                    enumerable: true,
                });
                Object.defineProperty(window.MouseEvent.prototype, 'changedTouches', {
                    get: function () {
                        return [{ clientX: this.clientX, clientY: this.clientY }];
                    },
                    configurable: true,
                    enumerable: true,
                });
                window.MouseEvent.prototype.__dfTouchPatched = true;
            }
        } catch (e2) {}
        const eventContactCache = (typeof WeakMap !== 'undefined') ? new WeakMap() : null;
        const baseTouchRadius = 14 + (_instanceHash % 4);
        function getEventContact(ev) {
            if (eventContactCache && ev && typeof ev === 'object') { const c = eventContactCache.get(ev); if (c) return c; }
            const res = { radius: Math.max(11, Math.min(23, baseTouchRadius + Math.round((Math.random() - 0.5) * 4))), pressure: +(0.58 + (Math.random() - 0.5) * 0.14).toFixed(2) };
            if (eventContactCache && ev && typeof ev === 'object') eventContactCache.set(ev, res);
            return res;
        }
        if (window.PointerEvent && PointerEvent.prototype) {
            const ptrSz = function() { return (this.buttons === 0 && this.type !== 'pointerdown') ? 1 : getEventContact(this).radius * 2; };
            defineGetters(PointerEvent.prototype, {
                width: ptrSz, height: ptrSz,
                pressure: function() { return (this.type === 'pointerup' || this.type === 'pointercancel' || (this.buttons === 0 && this.type !== 'pointerdown')) ? 0 : getEventContact(this).pressure; }
            });
        }
        if (typeof Touch !== 'undefined' && Touch.prototype) {
            defineGetters(Touch.prototype, {
                radiusX: function() { return getEventContact(this).radius; },
                radiusY: function() { return getEventContact(this).radius + 1; },
                force: function() { return getEventContact(this).pressure; }
            });
        }
        if (window.matchMedia) {
            const origMatchMedia = window.matchMedia;
            const mqlProto = (typeof MediaQueryList !== 'undefined' && MediaQueryList.prototype) ? MediaQueryList.prototype : Object.prototype;
            const mqlAddL = makeNative(function addListener() {}, 'addListener'), mqlRemL = makeNative(function removeListener() {}, 'removeListener');
            const mqlAddEL = makeNative(function addEventListener() {}, 'addEventListener'), mqlRemEL = makeNative(function removeEventListener() {}, 'removeEventListener');
            const makeMql = function(query, matches) {
                const mql = Object.create(mqlProto);
                Object.defineProperties(mql, {
                    matches: { value: matches, enumerable: true, configurable: true }, media: { value: String(query), enumerable: true, configurable: true }, onchange: { value: null, writable: true, enumerable: true, configurable: true },
                    addListener: { value: mqlAddL, configurable: true }, removeListener: { value: mqlRemL, configurable: true }, addEventListener: { value: mqlAddEL, configurable: true }, removeEventListener: { value: mqlRemEL, configurable: true }, dispatchEvent: { value: falseNative, configurable: true }
                });
                return mql;
            };
            window.matchMedia = makeNative(function matchMedia(query) {
                const q = (query || '').toLowerCase();
                if (/(?:any-)?hover:\s*none|(?:any-)?pointer:\s*coarse/.test(q)) return makeMql(query, true);
                if (/(?:any-)?hover:\s*hover|(?:any-)?pointer:\s*fine/.test(q)) return makeMql(query, false);
                return origMatchMedia.apply(this, arguments);
            }, 'matchMedia');
        }
    } catch (e) {}

    // 7 & 10. Sensors & EventTarget - Untouched native browser implementations

    // 8. Coherent Screen & Orientation
    try {
        if (window.screen) {
            const getW = function() { return window.innerWidth || 1280; }, getH = function() { return window.innerHeight || 720; };
            defineProp(window.screen, 'colorDepth', 24); defineProp(window.screen, 'pixelDepth', 24);
            defineProp(window.screen, 'width', getW); defineProp(window.screen, 'height', getH);
            defineProp(window.screen, 'availWidth', getW); defineProp(window.screen, 'availHeight', getH);
            if (window.screen.orientation) defineGetters(window.screen.orientation, { type: function() { return 'landscape-primary'; }, angle: function() { return 90; } });
        }
    } catch (e) {}

    // 9. Cordova Device Plugin Identity Synchronization
    function patchCordovaDevice() { try { if (window.device) applyDevProps(window.device); } catch (e) {} }
    patchCordovaDevice();
    if (typeof document !== 'undefined' && document.addEventListener) document.addEventListener('deviceready', patchCordovaDevice, false);
    try {
        let _curDev = window.device;
        Object.defineProperty(window, 'device', {
            get: makeNative(function() { if (_curDev) applyDevProps(_curDev); return _curDev; }, 'get device'),
            set: makeNative(function(val) { _curDev = val; if (_curDev) applyDevProps(_curDev); }, 'set device'),
            configurable: true, enumerable: true
        });
    } catch (e) {}
    if (window.cordova && window.cordova.define) {
        const origDefine = window.cordova.define;
        window.cordova.define = makeNative(function define(id, factory) {
            if (id === 'cordova-plugin-device.device') {
                return origDefine.call(window.cordova, id, function(require, exports, module) {
                    factory(require, exports, module);
                    const dev = module.exports;
                    if (dev) {
                        applyDevProps(dev);
                        if (dev.getInfo) {
                            const origGetInfo = dev.getInfo;
                            dev.getInfo = makeNative(function getInfo(success, error) { origGetInfo.call(dev, function(info) { applyDevProps(info); success(info); }, error); }, 'getInfo');
                        }
                    }
                });
            }
            return origDefine.apply(this, arguments);
        }, 'define');
    }

    try {
        if (PeerConn && PeerConn.prototype) {
            const _rePrivateIp = /(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}/g;
            ['createOffer', 'createAnswer'].forEach(function(name) {
                const origFn = PeerConn.prototype[name];
                if (origFn) PeerConn.prototype[name] = makeNative(function() {
                    return origFn.apply(this, arguments).then(function(desc) { if (desc && desc.sdp) desc.sdp = desc.sdp.replace(_rePrivateIp, _fakeLocalIp); return desc; });
                }, name);
            });
            ['localDescription', 'currentLocalDescription', 'pendingLocalDescription'].forEach(function(prop) {
                const desc = Object.getOwnPropertyDescriptor(PeerConn.prototype, prop);
                if (desc && desc.get) {
                    Object.defineProperty(PeerConn.prototype, prop, {
                        get: makeNative(function() {
                            const val = desc.get.apply(this, arguments);
                            if (val && val.sdp && /(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}/.test(val.sdp)) {
                                try { Object.defineProperty(val, 'sdp', { value: val.sdp.replace(_rePrivateIp, _fakeLocalIp), configurable: true, enumerable: true }); } catch (e) {}
                            }
                            return val;
                        }, 'get ' + prop), configurable: true, enumerable: true
                    });
                }
            });
            if (PeerConn.prototype.addIceCandidate) {
                const origAddIce = PeerConn.prototype.addIceCandidate;
                PeerConn.prototype.addIceCandidate = makeNative(function addIceCandidate(c) { scrubCandidate(c); return origAddIce.apply(this, arguments); }, 'addIceCandidate');
            }
            const origOnIceDesc = Object.getOwnPropertyDescriptor(PeerConn.prototype, 'onicecandidate');
            if (origOnIceDesc && origOnIceDesc.set) {
                const iceHandlerMap = new WeakMap();
                Object.defineProperty(PeerConn.prototype, 'onicecandidate', {
                    get: makeNative(function() { return iceHandlerMap.get(this) || null; }, 'get onicecandidate'),
                    set: makeNative(function(fn) {
                        if (typeof fn === 'function') {
                            iceHandlerMap.set(this, fn); const self = this;
                            origOnIceDesc.set.call(this, function(evt) { if (evt && evt.candidate) scrubCandidate(evt.candidate); return fn.call(self, evt); });
                        } else { iceHandlerMap.delete(this); origOnIceDesc.set.call(this, null); }
                    }, 'set onicecandidate'), configurable: true, enumerable: true
                });
            }
        }
    } catch (e) {}

    // 11. Per-Instance Deterministic Audio & Font Coherence
    try {
        const Actx = window.AudioContext || window.webkitAudioContext;
        if (Actx && Actx.prototype) defineGetters(Actx.prototype, { sampleRate: function() { return 48000; } });
        if (window.OfflineAudioContext && OfflineAudioContext.prototype.startRendering) {
            const origStartRendering = OfflineAudioContext.prototype.startRendering, audioSeedJitter = ((_instanceHash % 97) + 1) * 1e-8;
            OfflineAudioContext.prototype.startRendering = makeNative(function startRendering() {
                return origStartRendering.apply(this, arguments).then(function(buffer) {
                    if (buffer && buffer.getChannelData) {
                        const chan = buffer.getChannelData(0);
                        if (chan && chan.length > 10) for (let j = (_instanceHash % 7); j < chan.length; j += 128) chan[j] += audioSeedJitter;
                    }
                    return buffer;
                });
            }, 'startRendering');
        }
        if (document.fonts && document.fonts.check) {
            const origFontsCheck = document.fonts.check, desktopFontsRx = /segoe ui|calibri|consolas|cambria|ms gothic|arial black|tahoma|lucida console|comic sans ms/i;
            document.fonts.check = makeNative(function check(font) { return (font && desktopFontsRx.test(font)) ? false : origFontsCheck.apply(this, arguments); }, 'check');
        }
    } catch (e) {}

    // 12. Outbound HTTP - Untouched native browser implementations

    // 12b. Non-CORS Static Asset & Market/Shop Image Sanitizer
    try {
        if (typeof HTMLImageElement !== 'undefined' && HTMLImageElement.prototype) {
            const origImageSetSrc = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, 'src');
            if (origImageSetSrc && origImageSetSrc.set) {
                const rawSetSrc = origImageSetSrc.set;
                Object.defineProperty(HTMLImageElement.prototype, 'src', {
                    set: function(val) {
                        if (typeof val === 'string' && (val.indexOf('static.ankama.com') !== -1 || val.indexOf('s.ankama.com') !== -1)) {
                            try { this.removeAttribute('crossOrigin'); this.crossOrigin = null; } catch (e) {}
                        }
                        return rawSetSrc.call(this, val);
                    },
                    get: origImageSetSrc.get,
                    configurable: true,
                    enumerable: true
                });
            }

            const origCrossOrigin = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, 'crossOrigin');
            if (origCrossOrigin && origCrossOrigin.set) {
                const rawSetCO = origCrossOrigin.set;
                Object.defineProperty(HTMLImageElement.prototype, 'crossOrigin', {
                    set: function(val) {
                        const curSrc = this.src || '';
                        if (curSrc.indexOf('static.ankama.com') !== -1 || curSrc.indexOf('s.ankama.com') !== -1) {
                            return rawSetCO.call(this, null);
                        }
                        return rawSetCO.call(this, val);
                    },
                    get: origCrossOrigin.get,
                    configurable: true,
                    enumerable: true
                });
            }
        }
    } catch (e) {}

    // 13. Child Iframe Disguise
    function disguiseFrameWindow(targetWin) {
        if (!targetWin || targetWin === window || disguisedFrames.has(targetWin)) return;
        try {
            disguisedFrames.add(targetWin);
            if (targetWin.Function && targetWin.Function.prototype) targetWin.Function.prototype.toString = customToString;
            const tNavProto = (targetWin.Navigator && targetWin.Navigator.prototype) ? targetWin.Navigator.prototype : targetWin.navigator;
            if (tNavProto) {
                for (const k in navOverrides) {
                    if (Object.prototype.hasOwnProperty.call(navOverrides, k) && navOverrides[k] !== undefined) {
                        (function(p, val) { try { Object.defineProperty(tNavProto, p, { get: makeNative(function() { return val; }, 'get ' + p), configurable: true, enumerable: true }); } catch (e) {} })(k, navOverrides[k]);
                    }
                }
            }
            if (targetWin.WebGLRenderingContext) wrapContext(targetWin.WebGLRenderingContext.prototype);
            if (targetWin.WebGL2RenderingContext) wrapContext(targetWin.WebGL2RenderingContext.prototype);
        } catch (e) {}
    }
    try {
        if (typeof HTMLIFrameElement !== 'undefined' && HTMLIFrameElement.prototype) {
            const origCWDesc = Object.getOwnPropertyDescriptor(HTMLIFrameElement.prototype, 'contentWindow');
            if (origCWDesc && origCWDesc.get) {
                Object.defineProperty(HTMLIFrameElement.prototype, 'contentWindow', {
                    get: makeNative(function() { const cw = origCWDesc.get.apply(this, arguments); if (cw) disguiseFrameWindow(cw); return cw; }, 'get contentWindow'),
                    set: origCWDesc.set, configurable: true, enumerable: true
                });
            }
        }
    } catch (e) {}

    // 14. Dofus Touch WebGL Context Optimizer, Context-Loss Auto-Recovery & Always-Active Frame Booster
    try {
        if (typeof HTMLCanvasElement !== 'undefined' && HTMLCanvasElement.prototype && HTMLCanvasElement.prototype.getContext) {
            const origCanvasGetCtx = HTMLCanvasElement.prototype.getContext;
            const hookedCanvases = (typeof WeakSet !== 'undefined') ? new WeakSet() : null;
            HTMLCanvasElement.prototype.getContext = makeNative(function getContext(type, attrs) {
                if (type === 'webgl' || type === 'webgl2' || type === 'experimental-webgl') {
                    const opts = (attrs && typeof attrs === 'object') ? Object.assign({}, attrs) : {};
                    opts.powerPreference = 'high-performance';
                    opts.failIfMajorPerformanceCaveat = false;
                    if (opts.antialias === undefined) opts.antialias = false;
                    if (hookedCanvases && !hookedCanvases.has(this)) {
                        hookedCanvases.add(this);
                        this.addEventListener('webglcontextlost', function(e) { if (e && e.preventDefault) e.preventDefault(); }, false);
                    }
                    const glCtx = origCanvasGetCtx.call(this, type, opts);
                    if (glCtx) wrapContext(Object.getPrototypeOf(glCtx));
                    return glCtx;
                }
                return origCanvasGetCtx.apply(this, arguments);
            }, 'getContext');
        }
    } catch (e) {}

    // 15. Per-Instance Deterministic 2D Canvas Fingerprint Jitter
    try {
        if (typeof HTMLCanvasElement !== 'undefined' && HTMLCanvasElement.prototype) {
            // A canvas must fingerprint the same way every time it is read.
            //
            // The noise below XORs one pixel in place. XOR is its own inverse, so the second call
            // on the same canvas flipped the pixel back and returned the untouched image: two
            // toDataURL() calls, two different hashes, inside one session. A fingerprint that
            // changes when you ask twice is a far stronger bot signal than no noise at all.
            const _noisedCanvases = (typeof WeakSet !== 'undefined') ? new WeakSet() : null;

            const applyCanvasMicroNoise = function(canvas) {
                try {
                    if (_noisedCanvases) {
                        if (_noisedCanvases.has(canvas)) return;
                        _noisedCanvases.add(canvas);
                    }
                    if (canvas.width > 4 && canvas.height > 4) {
                        const ctx2d = canvas.getContext('2d');
                        if (ctx2d) {
                            const px = (_instanceHash % (canvas.width - 2)) + 1;
                            const py = ((_instanceHash >>> 16) % (canvas.height - 2)) + 1;
                            const img = ctx2d.getImageData(px, py, 1, 1);
                            if (img && img.data && img.data.length >= 4) {
                                img.data[0] ^= ((_instanceHash & 1) ? 1 : 2);
                                img.data[1] ^= (((_instanceHash >>> 3) & 1) ? 1 : 2);
                                img.data[2] ^= (((_instanceHash >>> 7) & 1) ? 1 : 2);
                                ctx2d.putImageData(img, px, py);
                            }
                        }
                    }
                } catch (e) {}
            };

            const origToDataURL = HTMLCanvasElement.prototype.toDataURL;
            if (origToDataURL) {
                HTMLCanvasElement.prototype.toDataURL = makeNative(function toDataURL(type, quality) {
                    applyCanvasMicroNoise(this);
                    return origToDataURL.apply(this, arguments);
                }, 'toDataURL');
            }

            const origToBlob = HTMLCanvasElement.prototype.toBlob;
            if (origToBlob) {
                HTMLCanvasElement.prototype.toBlob = makeNative(function toBlob(callback, type, quality) {
                    applyCanvasMicroNoise(this);
                    return origToBlob.apply(this, arguments);
                }, 'toBlob');
            }
        }

        if (typeof CanvasRenderingContext2D !== 'undefined' && CanvasRenderingContext2D.prototype.getImageData) {
            const origGetImageData = CanvasRenderingContext2D.prototype.getImageData;
            CanvasRenderingContext2D.prototype.getImageData = makeNative(function getImageData(sx, sy, sw, sh) {
                const res = origGetImageData.apply(this, arguments);
                if (res && res.data && res.data.length >= 16) {
                    const p1 = ((_instanceHash >>> 0) % (res.data.length / 4 | 0)) * 4;
                    const p2 = ((_instanceHash >>> 16) % (res.data.length / 4 | 0)) * 4;
                    res.data[p1] ^= ((_instanceHash & 1) ? 1 : 2);
                    res.data[p2 + 1] ^= (((_instanceHash >>> 3) & 1) ? 1 : 2);
                    res.data[p1 + 2] ^= (((_instanceHash >>> 7) & 1) ? 1 : 2);
                }
                return res;
            }, 'getImageData');
        }
    } catch (e) {}

    // 16. Natural Behavioral Desynchronization (~20ms Input & Touch Micro-Jitter)
    // NOTE: Event.prototype.timeStamp jitter disabled to preserve smooth 60fps input & tween delta-times

    // 17. In-Game Moderator & Private Message Sentinel
    try {
        const _recentAlerts = new Set();
        const triggerWhisperAlert = function(sender, text, isMod, channel) {
            try {
                const key = (sender || '') + ':' + (text || '').substring(0, 32);
                if (_recentAlerts.has(key)) return;
                _recentAlerts.add(key);
                if (_recentAlerts.size > 100) {
                    const it = _recentAlerts.values().next();
                    if (!it.done) _recentAlerts.delete(it.value);
                }

                // Web Audio tone alert inside browser
                try {
                    const AudioCtx = window.AudioContext || window.webkitAudioContext;
                    if (AudioCtx) {
                        const ctx = new AudioCtx();
                        const osc = ctx.createOscillator();
                        const gain = ctx.createGain();
                        osc.type = isMod ? 'sawtooth' : 'sine';
                        osc.frequency.setValueAtTime(isMod ? 987.77 : 659.25, ctx.currentTime); // B5 or E5
                        gain.gain.setValueAtTime(0.15, ctx.currentTime);
                        gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.4);
                        osc.connect(gain);
                        gain.connect(ctx.destination);
                        osc.start();
                        osc.stop(ctx.currentTime + 0.4);
                    }
                } catch (audioErr) {}

                // Dispatch to C# Host Form
                if (window.chrome && window.chrome.webview) {
                    window.chrome.webview.postMessage({
                        type: 'MOD_WHISPER_ALERT',
                        sender: sender || 'Unknown',
                        text: text || '',
                        isMod: !!isMod,
                        channel: channel || 'whisper',
                        instanceHash: _instanceHash.toString(16),
                        timestamp: Date.now()
                    });
                }
                console.warn('[SENTINEL] In-Game Alert detected from:', sender, 'isMod:', isMod, 'msg:', text);
            } catch (e) {}
        };

        // Test hook callable programmatically or in test scripts
        window.__triggerModWhisperTest = triggerWhisperAlert;

        // WebSocket - Untouched native browser implementation
    } catch (e) {}

    // 18. Spatial & Temporal Input Desynchronizer
    // NOTE: MouseEvent coordinate jitter disabled to prevent diamond grid cell hit-test miss on map change triggers

    // 19. AI Commander & Co-Op Action Agent (Stealth Human-like Action Execution)
    try {
        let _activeDirectives = {};

        const triggerNaturalClick = function(targetEl, offsetX, offsetY, onComplete) {
            if (!targetEl) return;
            const rect = targetEl.getBoundingClientRect();
            const cx = rect.left + (offsetX !== undefined ? offsetX : rect.width / 2);
            const cy = rect.top + (offsetY !== undefined ? offsetY : rect.height / 2);

            // Apply Section 18 Spatial Gaussian Jitter (+- 2..4 px)
            const jitterX = cx + ((_instanceHash % 7) - 3) + (Math.random() * 2 - 1);
            const jitterY = cy + (((_instanceHash >>> 4) % 7) - 3) + (Math.random() * 2 - 1);

            // Natural human dwell time: 65 - 125 ms
            const dwellMs = 65 + (Math.random() * 60 | 0);

            const downEvt = new MouseEvent('mousedown', { bubbles: true, cancelable: true, clientX: jitterX, clientY: jitterY, detail: 1 });
            targetEl.dispatchEvent(downEvt);

            setTimeout(function() {
                const upEvt = new MouseEvent('mouseup', { bubbles: true, cancelable: true, clientX: jitterX, clientY: jitterY, detail: 1 });
                const clickEvt = new MouseEvent('click', { bubbles: true, cancelable: true, clientX: jitterX, clientY: jitterY, detail: 1 });
                targetEl.dispatchEvent(upEvt);
                targetEl.dispatchEvent(clickEvt);
                if (typeof onComplete === 'function') onComplete();
            }, dwellMs);
        };

        const triggerNaturalDoubleClick = function(targetEl, offsetX, offsetY, onComplete) {
            if (!targetEl) return;
            const rect = targetEl.getBoundingClientRect();
            const cx = rect.left + (offsetX !== undefined ? offsetX : rect.width / 2);
            const cy = rect.top + (offsetY !== undefined ? offsetY : rect.height / 2);

            // 1st Click Spatial Jitter
            const j1x = cx + ((_instanceHash % 7) - 3) + (Math.random() * 2 - 1);
            const j1y = cy + (((_instanceHash >>> 4) % 7) - 3) + (Math.random() * 2 - 1);
            const dwell1 = 60 + (Math.random() * 55 | 0);

            targetEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, clientX: j1x, clientY: j1y, detail: 1 }));
            setTimeout(function() {
                targetEl.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, clientX: j1x, clientY: j1y, detail: 1 }));
                targetEl.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, clientX: j1x, clientY: j1y, detail: 1 }));

                // Human inter-click delay (95 - 175 ms)
                const interClickDelay = 95 + (Math.random() * 80 | 0);
                setTimeout(function() {
                    // 2nd Click Finger Micro-Shift (+- 1 px drift)
                    const j2x = j1x + (Math.random() * 2 - 1);
                    const j2y = j1y + (Math.random() * 2 - 1);
                    const dwell2 = 60 + (Math.random() * 55 | 0);

                    targetEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, clientX: j2x, clientY: j2y, detail: 2 }));
                    setTimeout(function() {
                        targetEl.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, clientX: j2x, clientY: j2y, detail: 2 }));
                        targetEl.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, clientX: j2x, clientY: j2y, detail: 2 }));
                        targetEl.dispatchEvent(new MouseEvent('dblclick', { bubbles: true, cancelable: true, clientX: j2x, clientY: j2y, detail: 2 }));
                        if (typeof onComplete === 'function') onComplete();
                    }, dwell2);
                }, interClickDelay);
            }, dwell1);
        };

        window.__triggerNaturalClick = triggerNaturalClick;
        window.__triggerNaturalDoubleClick = triggerNaturalDoubleClick;

        window.__executeCommanderDirective = function(directive) {
            try {
                if (typeof directive === 'string') directive = JSON.parse(directive);
                const action = ((directive && directive.action) || '').toUpperCase();
                console.log('[AI Commander] Received directive:', action, directive);

                const runRotation = function(meta) {
                    const rotation = (meta && meta.rotation) || [];
                    console.log('[AI Commander] Executing tactical plan (' + ((meta && meta.stance) || 'COMBAT') + ') with ' + rotation.length + ' actions against ' + ((meta && meta.target_name) || 'target'));
                    const executeStep = function(stepIndex) {
                        if (stepIndex >= rotation.length) {
                            console.log('[AI Commander] Completed rotation execution.');
                            return;
                        }
                        const step = rotation[stepIndex] || {};
                        let spellEl = document.querySelector('[data-spell-id="' + step.spell_id + '"], .spell-' + step.spell_id + ', [title*="' + step.spell_name + '"]');
                        if (!spellEl) {
                            const hotbarSlots = document.querySelectorAll('.hotbar-slot, .spell-slot, .slot-spell');
                            if (hotbarSlots && hotbarSlots[stepIndex]) spellEl = hotbarSlots[stepIndex];
                        }
                        if (spellEl) {
                            triggerNaturalClick(spellEl, undefined, undefined, function() {
                                const targetPause = 250 + (Math.random() * 200 | 0);
                                setTimeout(function() {
                                    const enemyEl = document.querySelector('.fighter-enemy, .target-cell, [data-cell-id]');
                                    if (enemyEl) triggerNaturalClick(enemyEl);
                                    const interSpellDelay = 400 + (Math.random() * 400 | 0);
                                    setTimeout(function() { executeStep(stepIndex + 1); }, interSpellDelay);
                                }, targetPause);
                            });
                        } else {
                            executeStep(stepIndex + 1);
                        }
                    };
                    setTimeout(function() { executeStep(0); }, 300 + (Math.random() * 300 | 0));
                };

                const handlers = {
                    PASS_TURN: function() {
                        const passBtn = document.querySelector('.pass-turn, .btn-turn, [data-action="pass"], .timeline-turn-pass');
                        if (passBtn) setTimeout(function() { triggerNaturalClick(passBtn); }, 400 + (Math.random() * 600 | 0));
                    },
                    AUTO_JOIN_COMBAT: function() {
                        const joinBtn = document.querySelector('.join-fight, .btn-join, .sword-fight, [data-action="join"]');
                        if (joinBtn) setTimeout(function() { triggerNaturalClick(joinBtn); }, 600 + (Math.random() * 800 | 0));
                    },
                    CLICK: function(d) {
                        if (!d || !d.selector) return;
                        const targetEl = document.querySelector(d.selector);
                        if (targetEl) triggerNaturalClick(targetEl, d.x, d.y);
                    },
                    DBLCLICK: function(d) {
                        if (!d || !d.selector) return;
                        const targetDbl = document.querySelector(d.selector);
                        if (targetDbl) triggerNaturalDoubleClick(targetDbl, d.x, d.y);
                    },
                    EXECUTE_TACTICAL_PLAN: function(d) { runRotation((d && d.metadata) || d); },
                    FOLLOW: function() { _activeDirectives['follow'] = true; },
                    STOP: function() { _activeDirectives = {}; }
                };

                const aliases = {
                    PASS: 'PASS_TURN',
                    JOIN: 'AUTO_JOIN_COMBAT',
                    AUTO_JOIN: 'AUTO_JOIN_COMBAT',
                    DOUBLE_CLICK: 'DBLCLICK',
                    EXECUTE_OPTIMAL_ROTATION: 'EXECUTE_TACTICAL_PLAN',
                    ATTACK: 'EXECUTE_TACTICAL_PLAN'
                };

                const key = aliases[action] || action;
                const handler = handlers[key];
                if (handler) handler(directive);

                return JSON.stringify({ status: 'ok', action: action, executed_at: Date.now() });
            } catch(err) {
                return JSON.stringify({ status: 'error', message: err.toString() });
            }
        };
    } catch (e) {}

    // 17b. Diagnostics - Untouched native browser implementations

    // Consolidated periodic background tick (~500ms) to avoid multiple concurrent intervals per instance.
    window.__agentRegisterPeriodicTick = function(fn) {
        if (!window.__agentPeriodicTicks) {
            window.__agentPeriodicTicks = [];
            window.setInterval(function() {
                const ticks = window.__agentPeriodicTicks;
                for (let i = 0; i < ticks.length; i++) {
                    try { ticks[i](); } catch (e) {}
                }
            }, 500);
        }
        window.__agentPeriodicTicks.push(fn);
    };

    // 18. Map Loading Transition & Black Screen Safeguard Watchdog
    try {
        let _mapStallStart = 0;
        const _mapWatchdogTick = function() {
            try {
                if (window.isoEngine) {
                    const ie = window.isoEngine;
                    const eggAlpha = (ie._loadingProgress && ie._loadingProgress.progressEgg && ie._loadingProgress.progressEgg.visible) ? ie._loadingProgress.progressEgg.alpha : 0;
                    const isTransitionActive = ie._isMapLoading || ie._loadingFadeInTransitionRunning || (eggAlpha > 0.1);
                    if (isTransitionActive) {
                        if (!_mapStallStart) {
                            _mapStallStart = Date.now();
                        } else if (Date.now() - _mapStallStart > 10000) {
                            console.warn('[MapWatchdog] Map transition exceeded 10s safeguard. Forcing display fade-out and scene refresh...');
                            _mapStallStart = 0;
                            if (typeof ie._runLoadingFadeOutTransition === 'function') {
                                ie._runLoadingFadeOutTransition();
                            }
                            if (ie._mapSceneTransitionGraphic) {
                                try { ie._mapSceneTransitionGraphic.remove(); } catch(e){}
                                ie._mapSceneTransitionGraphic = null;
                            }
                            if (ie._loadingProgress) {
                                try { ie._loadingProgress.hide(); } catch(e){}
                            }
                            if (ie.mapScene && typeof ie.mapScene.requireCompleteRefresh === 'function') {
                                ie.mapScene.requireCompleteRefresh();
                            }
                            if (window.foreground && typeof window.foreground.unlock === 'function') {
                                try { window.foreground.unlock('loadMap'); } catch(e){}
                                try { window.foreground.unlock('quickReconnection'); } catch(e){}
                                window.foreground.locked = false;
                            }
                            if (window.dofus && window.dofus.connectionManager && typeof window.dofus.connectionManager.unlockMessages === 'function') {
                                try { window.dofus.connectionManager.unlockMessages(); } catch(e){}
                            }
                            if (ie.actorManager) {
                                try {
                                    if (typeof ie.actorManager.unpause === 'function') ie.actorManager.unpause();
                                    if (ie.actorManager.userActor) ie.actorManager.userActor.moving = false;
                                } catch(e) {
                                    // Log actor manager error but don't block map loading
                                    console.warn(`Actor manager error during map load: ${e && e.message || e}`);
                                }
                            }
                            ie._isMapLoading = false;
                            ie._loadingFadeInTransitionRunning = false;
                        }
                    } else {
                        _mapStallStart = 0;
                    }
                }
            } catch(e) {
                // Log map watchdog error but don't block map loading
                console.warn(`Map watchdog error: ${e && e.message || e}`);
            }
        };
        window.__agentRegisterPeriodicTick(_mapWatchdogTick);
    } catch (e) {
        // Log periodic tick registration error but don't block map loading
        console.warn(`Periodic tick registration error: ${e && e.message || e}`);
    }

    // 20. Fetch intercept — silence all /logger POSTs
    try {
        const _nativeFetch = window.fetch;
        window.fetch = function(url, opts) {
            const u = (typeof url === 'string') ? url : (url && url.url) || '';
            if (u.indexOf('/logger') !== -1) {
                return Promise.resolve(new Response(null, { status: 204, statusText: 'No Content' }));
            }
            return _nativeFetch.apply(this, arguments);
        };
    } catch(e) {}

    // 21. Adjust SDK globals stub — prevent Adjust from initialising
    try {
        let _adjustCallCount = 0;
        let _adjustLogged = false;
        const _adjustNoop = function(methodName) {
            return function() {
                _adjustCallCount++;
                if (!_adjustLogged) {
                    _adjustLogged = true;
                    try { console.log('[AgentDiag] Adjust SDK stub intercepted invocation: ' + (methodName || 'unknown')); } catch (e) {}
                }
            };
        };
        window.__agentAdjustCallCount = function() { return _adjustCallCount; };
        // Every method, not a hand-written list. Build 1.74.9 calls
        // `Adjust.create(config)` during boot and the old literal did not define
        // `create`, so the init chain threw one step further along than before
        // ("r.create is not a function"). A Proxy cannot go out of date when the
        // SDK grows a method.
        const _adjustNoopObj = new Proxy({}, {
            get: function(t, key) {
                if (key === 'then') return undefined;
                if (key === 'isEnabled') return function() { return false; };
                if (key === 'getAdid' || key === 'getAttribution') return function() { return null; };
                return _adjustNoop(key);
            }
        });
        if (!window.Adjust) window.Adjust = _adjustNoopObj;
        if (!window.AdjustConfig) {
            // Client build 1.74.9 calls `new AdjustConfig(...)` then
            // `h.setLogLevel(...)` during boot. Returning a bare `{}` made that
            // throw "h.setLogLevel is not a function", which killed initialisation
            // and left the game on a black screen. A Proxy answers every method
            // the SDK might call, so no version of the init chain can throw here.
            window.AdjustConfig = function() {
                return new Proxy({}, {
                    get: function(t, key) {
                        if (key === 'then') return undefined;
                        return _adjustNoop;
                    }
                });
            };
            window.AdjustConfig.LogLevel = { VERBOSE: 'verbose', DEBUG: 'debug', INFO: 'info', WARN: 'warn', ERROR: 'error', ASSERT: 'assert', SUPPRESS: 'suppress' };
        }
        if (!window.AdjustEvent) {
            window.AdjustEvent = function(token) {
                return new Proxy({ token: token }, {
                    get: function(t, key) {
                        if (key === 'then') return undefined;
                        if (key === 'token') return token;
                        return _adjustNoop;
                    }
                });
            };
        }
    } catch(e) {}

    // 22. HAAPI sendKPIEvent intercept via window.dofus setter
    try {
        let _dofusReal = window.dofus;
        Object.defineProperty(window, 'dofus', {
            configurable: true,
            get: function() { return _dofusReal; },
            set: function(v) {
                _dofusReal = v;
                if (v && v.sendKPIEvent) {
                    v.sendKPIEvent = function() { return Promise.resolve(); };
                }
            }
        });
        if (_dofusReal && _dofusReal.sendKPIEvent) {
            _dofusReal.sendKPIEvent = function() { return Promise.resolve(); };
        }
    } catch(e) {}

    // 23. storage.estimate() normaliser — consistent profile
    try {
        if (navigator.storage && navigator.storage.estimate) {
            const _nativeEstimate = navigator.storage.estimate.bind(navigator.storage);
            Object.defineProperty(navigator.storage, 'estimate', {
                configurable: true,
                writable: true,
                value: function() {
                    return Promise.resolve({ quota: 2147483648, usage: 104857600 });
                }
            });
        }
    } catch(e) {}

    // 24. permissions.query profile normaliser — consistent 'prompt' state
    try {
        if (navigator.permissions && navigator.permissions.query) {
            const _nativeQuery = navigator.permissions.query.bind(navigator.permissions);
            navigator.permissions.query = function(descriptor) {
                const safe = ['geolocation','notifications','push','midi','camera','microphone',
                            'speaker','device-info','background-fetch','background-sync',
                            'bluetooth','persistent-storage','ambient-light-sensor',
                            'accelerometer','gyroscope','magnetometer','clipboard-read',
                            'clipboard-write','payment-handler','idle-detection'];
                if (descriptor && safe.indexOf(descriptor.name) !== -1) {
                    return Promise.resolve({ state: 'prompt', onchange: null });
                }
                return _nativeQuery(descriptor);
            };
        }
    } catch(e) {}

    // 25. High-Speed Auto-Fight Pipeline with Floating HUD, F2 Hotkey, and C# Sync
    try {
        const FarmBot = {
            enabled: false,
            config: {
                autoReadyDelayMs: 20,   // Delay before GameFightTurnReadyMessage
                autoFinishDelayMs: 15   // Delay before GameFightTurnFinishMessage
            },
            state: {
                inFight: false,
                myTurn: false,
                // A placement message is only actionable while the bot is
                // enabled, but it stays valid until someone readies: the fight
                // cannot start without that click. Keeping the last one lets an
                // enable that arrives late still start the fight.
                placement: null,
                readied: false,
                readying: false,
                lastTurnId: null,
                turnStartedAt: 0
            },

            // Farm session counters. The learning loop is only as good as the
            // outcome data: `farm.start` used to return an ack with no numbers,
            // so every live session produced `unverified` and taught nothing.
            // Everything here is measured by diffing the client's own state
            // around a fight, never inferred from a plan.
            session: {
                startedAt: null,
                fights: 0,
                wins: 0,
                losses: 0,
                kills: 0,
                xp: 0,
                kamas: 0,
                drops: {},          // gid -> quantity gained
                _pre: null,
                _monsters: 0
            },

            resetSession: function() {
                this.session = {
                    startedAt: Date.now(), fights: 0, wins: 0, losses: 0, kills: 0,
                    xp: 0, kamas: 0, drops: {}, _pre: null, _monsters: 0
                };
                return this.sessionSummary();
            },

            sessionSummary: function() {
                const s = this.session || {};
                const minutes = s.startedAt ? (Date.now() - s.startedAt) / 60000 : 0;
                const drops = s.drops || {};
                let dropTotal = 0;
                for (const g in drops) { if (Object.prototype.hasOwnProperty.call(drops, g)) dropTotal += drops[g]; }
                return {
                    fights: s.fights || 0,
                    wins: s.wins || 0,
                    losses: s.losses || 0,
                    kills: s.kills || 0,
                    drops: drops,
                    drop_count: dropTotal,
                    xp: s.xp || 0,
                    kamas: s.kamas || 0,
                    minutes: Math.round(minutes * 100) / 100,
                    kills_per_minute: minutes > 0.05 ? Math.round((s.kills || 0) / minutes * 100) / 100 : null,
                    xp_per_minute: minutes > 0.05 ? Math.round((s.xp || 0) / minutes) : null,
                    kamas_per_minute: minutes > 0.05 ? Math.round((s.kamas || 0) / minutes) : null
                };
            },

            countMonsters: function() {
                let count = 0;
                try {
                    if (window.isoEngine && window.isoEngine.actorManager) {
                        const am = window.isoEngine.actorManager;
                        const ids = (typeof am.getActorsIDList === 'function') ? am.getActorsIDList() : [];
                        for (let i = 0; i < ids.length; i++) {
                            const a = am.getActor(ids[i]);
                            let fighter = null;
                            try { fighter = (a && typeof a.getFighter === 'function') ? a.getFighter() : null; } catch(e) {}
                            let isMonster = false;
                            try { isMonster = !!(fighter && typeof fighter.isMonster === 'function' && fighter.isMonster()); } catch(e) {}
                            if (isMonster) count += 1;
                        }
                    }
                } catch(e) {}
                return count;
            },

            openFight: function() {
                const s = this.session;
                try {
                    s._pre = (typeof window.__agentSnapshot === 'function')
                        ? window.__agentSnapshot() : null;
                } catch (ePre) { s._pre = null; }
                s._monsters = this.countMonsters();
                // Fighters may not be registered with the actor manager yet
                // when Starting arrives (measured live: the count read 0 for
                // a fought monster, so a won fight recorded no kills).
                // Recount once the board is up.
                try {
                    const selfRef = this;
                    setTimeout(function() {
                        try {
                            if (!selfRef.session._monsters) {
                                selfRef.session._monsters = selfRef.countMonsters();
                            }
                        } catch (eRecount) {}
                    }, 800);
                } catch (eCount) {}
                // Stamped so closeFight can tell this fight's verdict from a stale one:
                // `__agentLastFightEnd` is only overwritten when a fight ends, so an
                // abandoned fight would otherwise inherit the previous fight's result.
                s._openedAt = Date.now();
            },

            closeFight: function() {
                const s = this.session;
                s.fights += 1;
                const pre = s._pre;
                let post = null;
                try {
                    post = (typeof window.__agentSnapshot === 'function')
                        ? window.__agentSnapshot() : null;
                } catch (ePost) { post = null; }
                s._pre = null;

                let xpGain = null;
                let kamasGain = null;
                if (pre && post) {
                    if (pre.xp != null && post.xp != null && post.xp >= pre.xp) xpGain = post.xp - pre.xp;
                    if (pre.kamas != null && post.kamas != null && post.kamas >= pre.kamas) kamasGain = post.kamas - pre.kamas;
                    // Item deltas are the drops. Only gains count: a sale is a
                    // negative delta and must never be recorded as a drop.
                    const preItems = (pre.inventory && pre.inventory.items) || [];
                    const postItems = (post.inventory && post.inventory.items) || [];
                    const before = {};
                    let i;
                    for (i = 0; i < preItems.length; i++) before[preItems[i].gid] = preItems[i].qty;
                    for (i = 0; i < postItems.length; i++) {
                        const gid = postItems[i].gid;
                        const delta = postItems[i].qty - (before[gid] || 0);
                        if (delta > 0) s.drops[gid] = (s.drops[gid] || 0) + delta;
                    }
                }

                // The verdict is the server's own end-of-fight result for this character
                // (`__agentLastFightEnd.won`, captured by the GameFightEndMessage handler
                // above, which runs closeFight itself). It used to be inferred from the xp
                // delta, on the assumption that a lost fight pays no xp. Measured false on
                // 2026-11-10: a fight that ended with the character dead and two monsters
                // alive still paid 518 xp, so a loss was counted as a win (session reported
                // "fights 2, wins 2" with one real victory). Every win rate the farm loop
                // reports was inflated by exactly those fights.
                let monsters = s._monsters || 0;
                if (!monsters) {
                    // Fall back to the end message's own results: dead entries
                    // that are not this character are the monsters it killed.
                    try {
                        const endRec = window.__agentLastFightEnd;
                        if (endRec && Object.prototype.toString.call(endRec.results) === '[object Array]') {
                            for (let mi = 0; mi < endRec.results.length; mi++) {
                                const mr = endRec.results[mi] || {};
                                if (String(mr.id) !== String(endRec.my_id) && mr.alive === false) monsters += 1;
                            }
                        }
                    } catch (eMon) {}
                }
                let verdict = null;
                try {
                    const end = window.__agentLastFightEnd;
                    if (end && typeof end.won === 'boolean'
                            && end.at != null && end.at >= (s._openedAt || 0)) {
                        verdict = end.won;
                    }
                } catch (eV) {}
                if (xpGain == null || kamasGain == null) {
                    // The experience/kamas packets can land after GameFightEnd,
                    // which makes both deltas read zero here; the end message
                    // itself carries this fighter's xp/kamas in its results.
                    try {
                        const endNow = window.__agentLastFightEnd;
                        if (endNow && endNow.my_id != null
                                && Object.prototype.toString.call(endNow.results) === '[object Array]') {
                            for (let ei = 0; ei < endNow.results.length; ei++) {
                                const erow = endNow.results[ei] || {};
                                if (String(erow.id) !== String(endNow.my_id)) continue;
                                if (xpGain == null && erow.xp != null) xpGain = Number(erow.xp);
                                if (kamasGain == null && erow.kamas != null) kamasGain = Number(erow.kamas);
                                break;
                            }
                        }
                    } catch (eXp) {}
                }
                if (verdict === null) verdict = (xpGain != null && xpGain > 0);
                if (verdict) {
                    s.wins += 1;
                    s.kills += monsters;
                } else {
                    s.losses += 1;
                }
                // Xp is paid either way -- a loss still awards it for what died first --
                // so it is recorded from the delta and never used as the outcome.
                if (xpGain != null && xpGain > 0) s.xp += xpGain;
                if (kamasGain != null && kamasGain > 0) s.kamas += kamasGain;
                s._monsters = 0;
                return this.sessionSummary();
            },

            setEnabled: function(val) {
                this.enabled = !!val;
                this.updateHud();
                this.syncToHost();
                if (this.enabled) this.resumeFight();
                console.log('[FarmBot] Auto-fight state: ' + (this.enabled ? 'ACTIVE (Sub-20ms turns)' : 'INACTIVE (Manual play)'));
            },

            // Enabling mid-fight is not too late. A fight entered through a
            // dialog or a quest starts in this client without `fight.join`, so
            // the placement message can arrive while the bot is off. The fight
            // is still sitting on the placement screen — nobody has readied —
            // and replaying that message is what turns the bot on in practice.
            resumeFight: function() {
                const self = this;
                if (!this.state.inFight) return;
                if (this.state.placement && !this.state.readied && !this.state.readying) {
                    const msg = this.state.placement;
                    setTimeout(function() {
                        if (!self.enabled || self.state.readied || self.state.readying) return;
                        try { self.placeAndReady(msg); } catch (e) {}
                    }, this.config.autoReadyDelayMs);
                }
                // A turn that began while the bot was off is only actionable
                // inside the server's turn window. Outside it, a cast would be
                // rejected and would look like a broken combat driver.
                if (this.state.myTurn && this.state.lastTurnId != null
                        && Date.now() - (this.state.turnStartedAt || 0) < 15000) {
                    const fighterId = this.state.lastTurnId;
                    setTimeout(function() {
                        if (!self.enabled || !self.state.myTurn) return;
                        self.executeOptimalTurn(null, fighterId);
                    }, 250);
                }
            },

            toggle: function() {
                this.setEnabled(!this.enabled);
            },

            // Spend unspent points on the automated path. Only while this bot is
            // driving and never mid-fight; `char.build` owns the actual choice.
            autoBuild: function() {
                if (!this.enabled || this.state.inFight) return null;
                if (this._lastBuildAt && Date.now() - this._lastBuildAt < 60000) return null;
                let chc = null, level = null;
                try {
                    const pd = window.gui.playerData;
                    chc = pd.characters.mainCharacter.characteristics;
                    level = Number(pd.characterBaseInformations
                        && pd.characterBaseInformations.level) || null;
                } catch (e) { return null; }
                const stats = Number(chc.statsPoints);
                const spells = Number(chc.spellsPoints);
                if (!(stats > 0) && !(spells > 0)) return null;
                // A rank the server refused at this character level is not asked
                // again: the spell cap moves only on a level-up, so repeating the
                // same request is one wasted packet every minute.
                const ask = this._spellAsk;
                const spellAllowed = !(ask && ask.level === level
                    && Date.now() - ask.at < 600000);
                if (!(stats > 0) && !spellAllowed) return null;
                this._lastBuildAt = Date.now();
                try {
                    const res = _agentHandlers['char.build']({
                        stats: stats > 0, spells: spellAllowed });
                    const data = res && res.data;
                    if (data && data.spell_rank_requested != null) {
                        this._spellAsk = { spell: data.spell,
                            rank: data.spell_rank_requested,
                            level: level, at: Date.now() };
                    }
                    return res;
                } catch (e) { return null; }
            },

            // -- the badge is the AI button -------------------------------------
            aiRunning: false,
            // Switch on, loop not up yet. The host pushes this from the same pair of
            // facts the row's toggle cell reads, so the two can never disagree.
            aiWaiting: false,

            aiToggle: function() {
                const self = this;
                const hud = document.getElementById('__farmbot_hud');
                const label = document.getElementById('__farmbot_hud_label');
                // Acknowledge the press immediately. Whether the host acts on it is a
                // separate question, and leaving the badge unchanged made a working
                // click look like a dead button.
                if (label && !this.aiRunning) label.textContent = 'AI: starting\u2026';
                if (hud && !this.aiRunning) hud.style.backgroundColor = '#b45309';
                try {
                    if (!(window.chrome && window.chrome.webview)) {
                        if (label) label.textContent = 'AI: no host';
                        return;
                    }
                    // Post the OBJECT, not JSON.stringify(obj). The stringified form
                    // arrives in C# as a JSON string with escaped quotes, and every
                    // type check there matches on "type":"X" — so it fell through
                    // silently. Posting the object makes the message readable by the
                    // host as-is, including on builds that predate the fix.
                    // The badge belongs to THIS window, so it acts on this instance
                    // only. It used to send stop_all, which made one client's button
                    // shut down every loop on the farm.
                    window.chrome.webview.postMessage({
                        type: 'AI_REQUEST',
                        action: (this.aiRunning || this.aiWaiting) ? 'stop_one' : 'start_one'
                    });
                } catch (e) {
                    if (label) label.textContent = 'AI: send failed';
                    return;
                }
                // If the host never answers, say so rather than pretending. A button
                // that quietly does nothing is the worst of the three outcomes.
                if (this._ackTimer) clearTimeout(this._ackTimer);
                this._ackTimer = setTimeout(function () {
                    if (self.aiPending) {
                        const l = document.getElementById('__farmbot_hud_label');
                        if (l) l.textContent = 'AI: no reply';
                    }
                }, 4000);
                this.aiPending = true;
            },

            setAiState: function(running, text, waiting) {
                this.aiRunning = !!running;
                // The switch can be ON while no loop exists yet: the host starts a
                // client, and the loop only exists once that client's window is up.
                // That is a real state, not an off state -- the row paints it
                // "AI WAIT" -- so the badge must say the same thing instead of
                // offering "AI: start" for a press that already happened.
                this.aiWaiting = !!waiting && !this.aiRunning;
                this.aiPending = false;
                if (this._ackTimer) { clearTimeout(this._ackTimer); this._ackTimer = null; }
                const hud = document.getElementById('__farmbot_hud');
                const label = document.getElementById('__farmbot_hud_label');
                if (hud) hud.title = text || (running ? 'AI running'
                    : (this.aiWaiting ? 'AI on, waiting for this client to be ready'
                                      : 'Start the AI'));
                if (!hud || !label) return;
                if (running) {
                    label.textContent = 'AI: running';
                    hud.style.backgroundColor = '#10b981';
                    hud.style.color = '#ffffff';
                    hud.style.border = '1px solid #34d399';
                    hud.style.boxShadow = '0 0 12px rgba(16,185,129,0.7)';
                } else if (this.aiWaiting) {
                    label.textContent = 'AI: waiting';
                    hud.style.backgroundColor = 'rgba(120, 53, 15, 0.9)';
                    hud.style.color = '#fbbf24';
                    hud.style.border = '1px solid rgba(251, 191, 36, 0.55)';
                    hud.style.boxShadow = '0 2px 8px rgba(0,0,0,0.3)';
                } else {
                    label.textContent = 'AI: start';
                    hud.style.backgroundColor = 'rgba(30, 41, 59, 0.85)';
                    hud.style.color = '#94a3b8';
                    hud.style.border = '1px solid rgba(100, 116, 139, 0.4)';
                    hud.style.boxShadow = '0 2px 8px rgba(0,0,0,0.3)';
                }
            },

            syncToHost: function() {
                try {
                    if (window.chrome && window.chrome.webview) {
                        window.chrome.webview.postMessage({
                            type: 'FARMBOT_STATE',
                            enabled: this.enabled
                        });
                    }
                } catch(e) {}
            },

            init: function() {
                this.createHud();
                this.bindKeyListeners();
                this.waitForConnection();
            },

            createHud: function() {
                const self = this;
                const POS_KEY = '__dofusfarm_hud_pos';

                function clampIntoView(x, y, el) {
                    const w = el.offsetWidth || 180, h = el.offsetHeight || 26;
                    const maxX = Math.max(0, window.innerWidth - w - 2);
                    const maxY = Math.max(0, window.innerHeight - h - 2);
                    return { x: Math.min(Math.max(0, x), maxX), y: Math.min(Math.max(0, y), maxY) };
                }

                function injectBadge() {
                    if (document.getElementById('__farmbot_hud')) return;
                    if (!document.body) { setTimeout(injectBadge, 300); return; }

                    const hud = document.createElement('div');
                    hud.id = '__farmbot_hud';
                    hud.style.position = 'fixed';
                    hud.style.zIndex = '999999';
                    hud.style.display = 'flex';
                    hud.style.alignItems = 'center';
                    hud.style.gap = '6px';
                    hud.style.padding = '4px 6px 4px 10px';
                    hud.style.borderRadius = '14px';
                    hud.style.fontFamily = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
                    hud.style.fontSize = '11px';
                    hud.style.fontWeight = 'bold';
                    hud.style.userSelect = 'none';
                    hud.style.boxShadow = '0 2px 8px rgba(0,0,0,0.4)';
                    hud.style.cursor = 'grab';
                    hud.style.touchAction = 'none';
                    hud.style.opacity = '0.92';

                    const label = document.createElement('span');
                    label.id = '__farmbot_hud_label';
                    label.style.cursor = 'pointer';
                    label.title = 'Click to toggle the fight AI, drag to move. F2 also toggles.';
                    hud.appendChild(label);

                    // A real two-way switch. This pill used to post `start_auto` on every
                    // click and repaint itself from a 2.5s timer, which is why it could
                    // turn the AI on but never off: there was no off path at all, and the
                    // label showed a guess rather than the host's answer. It now acts on
                    // THIS window (`start_one` / `stop_one`, the way the badge already
                    // does -- `start_auto` used the AI page's shared selection, so a click
                    // here could start a loop for some other instance) and it repaints
                    // from `setAiState`, which is the state the host pushes.
                    const auto = document.createElement('span');
                    auto.id = '__farmbot_hud_auto';
                    auto.style.cursor = 'pointer';
                    auto.style.padding = '2px 7px';
                    auto.style.borderRadius = '10px';
                    auto.style.color = '#fff';
                    hud.appendChild(auto);

                    function paintPill() {
                        const running = !!self.aiRunning;
                        const waiting = !!self.aiWaiting && !running;
                        auto.textContent = running ? '■ Auto' : (waiting ? '⏳ Auto' : '▶ Auto');
                        auto.style.background = running ? 'rgba(5,150,105,0.95)'
                                            : (waiting ? 'rgba(180,83,9,0.9)'
                                                       : 'rgba(37,99,235,0.9)');
                        auto.title = running ? 'Stop the autonomous AI loop for this client'
                                    : (waiting ? 'AI is on; the loop starts once this client is ready'
                                               : 'Start the autonomous AI loop for this client');
                    }
                    paintPill();
                    auto.onclick = function(e) {
                        e.stopPropagation();
                        const running = !!self.aiRunning;
                        // Waiting is an ON switch with no loop yet: the click is a
                        // cancel, so it has to travel as stop_one. Sending start_one
                        // again asked for a loop that was already asked for, and the
                        // host's own cancel branch (ToggleAi) was never reached.
                        const waiting = !!self.aiWaiting && !running;
                        auto.textContent = running ? '…stopping'
                                         : (waiting ? '…cancelling' : '…starting');
                        try {
                            window.chrome.webview.postMessage({
                                type: 'AI_REQUEST', action: (running || waiting) ? 'stop_one' : 'start_one'
                            });
                        } catch (err) {
                            auto.textContent = 'no host';
                        }
                        // No timer back to the old text: if the host does not answer, the
                        // pill stays at "…starting" and that silence is the finding.
                    };

                    // The host is the only authority on whether a loop runs, so the pill
                    // repaints whenever the badge's own state setter runs. Wrapped, not
                    // replaced, and once: `setAiState` also paints the label and colour.
                    if (typeof self.setAiState === 'function' && !self._pillTracksState) {
                        self._pillTracksState = true;
                        const setAiStateUnderneath = self.setAiState;
                        self.setAiState = function() {
                            const out = setAiStateUnderneath.apply(this, arguments);
                            try { paintPill(); } catch (ePaint) {}
                            return out;
                        };
                    }

                    // --- position: restored from the last drag -----------------
                    let pos = null;
                    try { pos = JSON.parse(localStorage.getItem(POS_KEY) || 'null'); } catch (e) {}
                    document.body.appendChild(hud);
                    if (pos && typeof pos.x === 'number' && typeof pos.y === 'number') {
                        let c = clampIntoView(pos.x, pos.y, hud);
                        hud.style.left = c.x + 'px';
                        hud.style.top = c.y + 'px';
                    } else {
                        hud.style.right = '12px';
                        hud.style.top = '10px';
                    }

                    // --- drag ---------------------------------------------------
                    let dragging = false, moved = false, offX = 0, offY = 0;
                    hud.addEventListener('pointerdown', function(e) {
                        if (e.target === auto) return;
                        const r = hud.getBoundingClientRect();
                        offX = e.clientX - r.left;
                        offY = e.clientY - r.top;
                        dragging = true;
                        moved = false;
                        hud.style.cursor = 'grabbing';
                        try { hud.setPointerCapture(e.pointerId); } catch (err) {}
                    });
                    hud.addEventListener('pointermove', function(e) {
                        if (!dragging) return;
                        if (!moved && (Math.abs(e.movementX) > 2 || Math.abs(e.movementY) > 2)) moved = true;
                        if (!moved) return;
                        const c = clampIntoView(e.clientX - offX, e.clientY - offY, hud);
                        hud.style.right = 'auto';
                        hud.style.left = c.x + 'px';
                        hud.style.top = c.y + 'px';
                    });
                    hud.addEventListener('pointerup', function(e) {
                        if (!dragging) return;
                        dragging = false;
                        hud.style.cursor = 'grab';
                        try { hud.releasePointerCapture(e.pointerId); } catch (err) {}
                        if (moved) {
                            const r = hud.getBoundingClientRect();
                            try {
                                localStorage.setItem(POS_KEY, JSON.stringify({ x: Math.round(r.left), y: Math.round(r.top) }));
                            } catch (err) {}
                        } else {
                            // The badge is the AI button: it asks the host to start
                            // or stop the agent loop. It used to toggle the auto-fight
                            // bot, which is a different system entirely — so pressing
                            // "the AI button" could never start the AI.
                            self.aiToggle();
                        }
                    });
                    hud.addEventListener('pointercancel', function() { dragging = false; hud.style.cursor = 'grab'; });

                    // Keep it on screen when the window is resized.
                    window.addEventListener('resize', function() {
                        if (!hud.style.left) return;
                        const r = hud.getBoundingClientRect();
                        const c = clampIntoView(r.left, r.top, hud);
                        hud.style.left = c.x + 'px';
                        hud.style.top = c.y + 'px';
                    });

                    self.updateHud();
                }
                if (document.readyState === 'loading') {
                    document.addEventListener('DOMContentLoaded', injectBadge);
                } else {
                    injectBadge();
                }
            },

            updateHud: function() {
                // The badge shows the AI loop's state. The farm bot has its own state
                // and no badge: a control labelled "AI" must control the AI.
                // `aiWaiting` has to survive a repaint -- a bare two-argument call
                // here was how a pending start turned back into "AI: start".
                this.setAiState(this.aiRunning, null, this.aiWaiting);
            },

            bindKeyListeners: function() {
                const self = this;
                window.addEventListener('keydown', function(e) {
                    if (e.key === 'F2') {
                        e.preventDefault();
                        self.toggle();
                    }
                }, true);
            },

            waitForConnection: function() {
                const self = this;
                const checkInterval = setInterval(function() {
                    if (window.dofus && window.dofus.connectionManager) {
                        clearInterval(checkInterval);
                        self.bindNetworkHooks(window.dofus.connectionManager);
                    }
                }, 300);
            },

            bindNetworkHooks: function(cm) {
                const self = this;
                console.log('[FarmBot] Bound to connection manager.');

                // Keep-alive heartbeat. During an automated run the loop can be busy
                // *reading* state without any packet on the wire; the client then starts
                // its inactivity countdown and finally calls
                // dofus.disconnect("INACTIVITY"). While the bot is driving -- auto-fight
                // on, or the AI loop alive (the host pushes aiRunning via __aiState) --
                // record activity on the client's own schedule every 20 s. Its _pingServer
                // timer turns that into one BasicPingMessage, exactly a live player's
                // cadence. Gated so a human who turns everything OFF still gets the normal
                // AFK logout. Single timer; cleared on disconnect below.
                self._cm = cm;
                if (!self._keepAliveTimer) {
                    self._keepAliveTimer = setInterval(function () {
                        if (!self.enabled && !self.aiRunning) return;
                        // Never at the login screen. The host auto-starts the AI the
                        // moment an instance launches, so `aiRunning` is already true
                        // while the guest login is still in progress; the keep-alive
                        // then flips the client's own activity tracker and its ping
                        // every 20 s, which keeps the half-open session alive and the
                        // account "busy" for the next login. A session that is not in
                        // the world has nothing to keep alive: the login screen does
                        // its own reconnect and an idle login is reaped by the server.
                        if (!_agentInWorld()) return;
                        window.__agentMarkActivity('timer');
                        // Level-up housekeeping rides this timer: an unattended run
                        // leveling past 10 with 35 points unspent was fighting at
                        // base stats. Cheap check (two numbers), throttled inside.
                        try { self.autoBuild(); } catch (e) {}
                    }, 20000);
                }

                // Manual-intervention instrument.
                //
                // The goal is measured partly as "zero manual interventions", and
                // until now nothing in the log could answer that: a run that a human
                // quietly steered and a run that ran alone looked identical on disk.
                // The client does distinguish them, though. Everything the agent
                // itself clicks is synthesised with `new MouseEvent(...)` +
                // `dispatchEvent(...)`, which the browser marks `isTrusted: false`;
                // a real finger on a real mouse arrives trusted. So counting trusted
                // input events while the loop is running counts human takeovers.
                //
                // Capture + passive, no preventDefault, no stopPropagation: it
                // observes and never interferes with the game's own handling, and it
                // never counts the agent's own input, so it cannot inflate activity or
                // keep a session alive that a human is no longer driving.
                if (!self._userInputInstalled && typeof document !== 'undefined') {
                    self._userInputInstalled = true;
                    // A takeover is a pointer landing on the client. `wheel` and `keydown`
                    // stay in the observed set -- they are real human input and the
                    // per-type breakdown is worth having -- but they are not takeovers:
                    // scrolling a spell list and typing in chat are what a run looks like
                    // when nobody is steering it. Measured 2026-11-10 on dofus-01: 1,078
                    // "interventions" accumulated from 99 rows, while the same rows'
                    // breakdown read mousedown 200 / keydown 1491 / wheel 152. A metric
                    // the goal is stated in cannot count a scroll wheel.
                    //
                    // One click is one takeover: a browser that has PointerEvent fires
                    // pointerdown *and* mousedown for the same press, so counting both
                    // doubled every click. `during_run_all` keeps the old, wider count so
                    // the difference stays auditable instead of silently disappearing.
                    const takeoverEvent = (window.PointerEvent)
                        ? { pointerdown: true }
                        : { mousedown: true, touchstart: true };
                    const ui = { trusted: 0, during_run: 0, during_run_all: 0,
                               by_type: {}, last_ts: 0 };
                    window.__agentUserInput = function () {
                        const copy = {};
                        for (const k in ui.by_type) {
                            if (Object.prototype.hasOwnProperty.call(ui.by_type, k)) copy[k] = ui.by_type[k];
                        }
                        return { trusted: ui.trusted, during_run: ui.during_run,
                                 during_run_all: ui.during_run_all,
                                 by_type: copy, last_ts: ui.last_ts };
                    };
                    const noteUserInput = function (ev) {
                        try {
                            if (!ev || ev.isTrusted !== true) return;
                            ui.trusted++;
                            ui.by_type[String(ev.type)] = (ui.by_type[String(ev.type)] || 0) + 1;
                            ui.last_ts = Date.now();
                            if (!self.aiRunning) return;
                            ui.during_run_all++;
                            if (takeoverEvent[String(ev.type)]) ui.during_run++;
                        } catch (e) { /* an instrument must never break a click */ }
                    };
                    ['pointerdown', 'mousedown', 'keydown', 'wheel', 'touchstart'].forEach(function (t) {
                        try { document.addEventListener(t, noteUserInput, { capture: true, passive: true }); } catch (e) { }
                    });
                }

                // Record why the game connection ends.
                //
                // The client already knows: `dofus.disconnect(reason)` logs
                // "connectionManager.disconnect: reason=..." and then
                // `disconnectAndReload` reloads the page. But a reload wipes the reason
                // before anyone can read it, so a session that ended in a kick looked
                // exactly like one that ended because the window closed — 62 closes and
                // 88 page loads in one log, with no way to tell them apart. Keeping the
                // reason on the host side is the difference between guessing and knowing.
                try {
                    const wrap = function (name) {
                        const orig = window.dofus && window.dofus[name];
                        if (typeof orig !== 'function' || orig.__agentWrapped) return;
                        const wrapped = function (reason) {
                            try {
                                const why = String(reason || 'CLIENT_CLOSING');
                                window.__agentLastDisconnect = { at: Date.now(), reason: why,
                                                                 via: name };
                                // Only attributes the kick when a claim was sent in the
                                // last few seconds AND the close came from the server.
                                // A client-side disconnect (INACTIVITY, a timeout) or a
                                // bare socket loss is not the server answering a
                                // validation; blaming it permanently retired an
                                // objective that had actually completed (13950/4262
                                // validated, then the session ended client-side).
                                try {
                                    if (window.__agentRecordKick) {
                                        const sc = window.__agentServerClosing;
                                        const srv = !!(sc && Date.now() - Number(sc.at || 0) < 5000);
                                        window.__agentRecordKick('dofus_' + name, why, srv);
                                    }
                                } catch (e) {}
                                // console.log, not info: the host captures log lines,
                                // and this must survive the reload that follows.
                                console.log('[AgentBridge] connection ended: reason=' + why
                                            + ' via ' + name);
                                try {
                                    if (window.chrome && window.chrome.webview) {
                                        window.chrome.webview.postMessage({
                                            type: 'AI_DISCONNECT', reason: why, via: name
                                        });
                                    }
                                } catch (e) {}
                            } catch (e) {}
                            // The connection is going away: stop pinging it. A crashed or
                            // closed loop must not keep the heartbeat alive across a reload.
                            try {
                                if (self._keepAliveTimer) {
                                    clearInterval(self._keepAliveTimer);
                                    self._keepAliveTimer = null;
                                }
                            } catch (e) {}
                            return orig.apply(this, arguments);
                        };
                        wrapped.__agentWrapped = true;
                        window.dofus[name] = wrapped;
                    };
                    wrap('disconnect');
                    wrap('disconnectAndReload');
                } catch (e) {}

                // Freshness stamps for quest claims. The quest model is
                // replaced from the server on map changes and quest messages;
                // a claim sent while that refresh is in flight, or right
                // after a map change, is checked against a state the server
                // may no longer hold. _questClaimCheck reads these.
                const stamp = function (name, field) {
                    try {
                        cm.on(name, function () { window[field] = Date.now(); });
                    } catch (e) {}
                };
                stamp('CurrentMapMessage', '__agentLastMapChange');
                stamp('QuestObjectiveValidatedMessage', '__agentLastQuestSync');
                stamp('QuestStepInfoMessage', '__agentLastQuestSync');
                stamp('QuestsUpdatedMessage', '__agentLastQuestSync');
                stamp('QuestStepStartedMessage', '__agentLastQuestSync');
                try {
                    cm.on('CurrentMapMessage', function () {
                        window.__mapQuestFlags = {};
                    });
                    cm.on('MapNpcsQuestStatusUpdateMessage', function (msg) {
                        try {
                            window.__agentLastQuestSync = Date.now();
                            window.__mapQuestFlags = {};
                            if (msg && msg.npcsIdsWithQuest && msg.questFlags) {
                                for (let i = 0; i < msg.npcsIdsWithQuest.length; i++) {
                                    const cid = msg.npcsIdsWithQuest[i];
                                    const flag = msg.questFlags[i];
                                    window.__mapQuestFlags[cid] = flag;
                                    const am = window.actorManager || (window.isoEngine && window.isoEngine.actorManager);
                                    const act = am && typeof am.getActor === 'function' ? am.getActor(cid) : null;
                                    if (act) act._questFlag = flag;
                                }
                            }
                        } catch (eQ) {}
                    });
                } catch (eMq) {}
                // The disconnect path also answers as a message before the page
                // reloads; recording here catches a kick even when the host-side
                // disconnect wrapper is not the code that fires.
                try {
                    cm.on('serverDisconnecting', function (msg) {
                        // The server has announced the close. This flag is the only
                        // signal that separates "the server did not like that
                        // packet" from "the socket dropped": the client answers both
                        // with dofus.disconnect("SOCKET_LOST").
                        window.__agentServerClosing = { at: Date.now(),
                            reason: (msg && msg.reason != null) ? msg.reason : null };
                        if (window.__agentRecordKick) {
                            window.__agentRecordKick('serverDisconnecting',
                                (msg && msg.reason != null) ? msg.reason : null, true);
                        }
                    });
                } catch (e) {}
                // A validation the server accepts is proof the claim was fine.
                // Clear the signature the close may have written a second earlier,
                // or one bad attribution would retire a working objective forever.
                try {
                    cm.on('QuestObjectiveValidatedMessage', function (msg) {
                        if (window.__agentClearKick && msg) {
                            window.__agentClearKick(msg.questId, msg.objectiveId);
                        }
                    });
                } catch (e) {}

                cm.on('GameFightStartingMessage', function(msg) {
                    // The ring outlives a fight; the next fight's battle log has to
                    // start at this message or the damage join re-reads the previous
                    // fight's casts (measured: fight 137's 194-row log contained fight
                    // 133's 7041/7051 casts and produced duplicate calibration pairs).
                    try {
                        if (window.__agentBattleRing && window.__agentBattleRing.length) window.__agentLastFightLog = window.__agentBattleRing.slice();
                        window.__agentBattleRing = [];
                        window.__agentBattleSigs = {};
                    } catch (eRing) {}
                    self.state.inFight = true;
                    self.state.myTurn = false;
                    self.state.placement = null;
                    self.state.readied = false;
                    self.state.readying = false;
                    self.state.lastTurnId = null;
                    self.state.turnStartedAt = 0;
                    self.openFight();
                });

                cm.on('GameFightPlacementPossiblePositionsMessage', function(msg) {
                    // Remember it even while disabled: the fight stays on this
                    // screen until a ready is sent, so the message is still
                    // valid once the bot is enabled a second later.
                    self.state.placement = msg;
                    window.__agentLastFightPlacement = {
                        at: Date.now(),
                        enabled: !!self.enabled,
                        challengers: (msg && msg.positionsForChallengers
                            && msg.positionsForChallengers.length) || 0
                    };
                    if (!self.enabled) return;
                    setTimeout(function() {
                        try { self.placeAndReady(msg); } catch (e) {}
                    }, self.config.autoReadyDelayMs);
                });

                // The server's authoritative movement broadcast. A fight move
                // request that the server refuses is indistinguishable from one
                // that lands unless this is recorded: the actor cell only changes
                // on this message, and without it a planner re-sends the same
                // move every tick until the turn budget expires.
                try {
                    cm.on('GameMapMovementMessage', function (msg) {
                        window.__agentLastServerMovement = { at: Date.now(),
                            fighter: msg && (msg.id != null ? msg.id : msg.actorId),
                            cell: msg && (msg.cellId != null ? msg.cellId : msg.cell),
                            keys: msg && msg.keyMovements ? msg.keyMovements.length : null };
                    });
                } catch (e) {}

                // Map-transition diagnostics. A refused ChangeMapMessage is silent:
                // the client stays put and nothing says why, so a stuck tutorial
                // step and a missing exit look identical. Record the outgoing
                // packet stream (names only) and every server answer that can
                // explain a refusal.
                try {
                    // A packet's arguments are diagnostics, not a secret store.
                    // AuthenticationTicketMessage carries the live session ticket,
                    // and these rings are persisted to logs and training data. The
                    // snapshot must never publish a credential-shaped value.
                    const _agentSecretPacketArg =
                        /^(ticket|password|pass|secret|token|salt|apikey|api_key|key)$/i;
                    const _agentPacketArgs = function (a) {
                        const out = {};
                        if (!a || typeof a !== 'object') return out;
                        let n = 0;
                        for (const k in a) {
                            if (!Object.prototype.hasOwnProperty.call(a, k)) continue;
                            if (n++ >= 8) break;
                            if (_agentSecretPacketArg.test(String(k))) continue;
                            let v = a[k];
                            if (v == null || typeof v === 'number'
                                    || typeof v === 'boolean'
                                    || typeof v === 'string') {
                                out[k] = typeof v === 'string' ? v.slice(0, 40) : v;
                            } else if (Object.prototype.toString.call(v) === '[object Array]') {
                                out[k] = 'array[' + v.length + ']';
                            } else {
                                out[k] = 'object';
                            }
                        }
                        return out;
                    };
                    const cmOut = window.__agentOutgoingRing
                        || (window.__agentOutgoingRing = []);
                    if (!cm.__agentOutWrapped && typeof cm.sendMessage === 'function') {
                        const origSend = cm.sendMessage;
                        cm.sendMessage = function (name) {
                            try {
                                const row = { at: Date.now(), name: String(name),
                                            args: _agentPacketArgs(arguments[1]) };
                                cmOut.push(row);
                                if (cmOut.length > 80) cmOut.splice(0, cmOut.length - 60);
                            } catch (e) {}
                            return origSend.apply(cm, arguments);
                        };
                        cm.__agentOutWrapped = true;
                    }
                } catch (e) {}
                try {
                    cm.on('MapComplementaryInformationsDataMessage', function (msg) {
                        window.__agentLastMapInfo = { at: Date.now(),
                            map: msg && (msg.mapId != null ? msg.mapId : msg.map),
                            sub_area: msg && msg.subAreaId };
                        try {
                            if (msg && msg.actors && Array.isArray(msg.actors)) {
                                window.__mapQuestFlags = window.__mapQuestFlags || {};
                                for (let ai = 0; ai < msg.actors.length; ai++) {
                                    const actInfo = msg.actors[ai];
                                    if (actInfo && actInfo.questFlag) {
                                        const acid = actInfo.contextualId != null ? actInfo.contextualId : actInfo.id;
                                        if (acid != null) {
                                            window.__mapQuestFlags[acid] = actInfo.questFlag;
                                            window.__mapQuestFlags[Number(acid)] = actInfo.questFlag;
                                        }
                                    }
                                }
                            }
                        } catch (eActors) {}
                    });
                } catch (e) {}
                try {
                    cm.on('GameRolePlayShowActorMessage', function (msg) {
                        try {
                            const inf = msg && (msg.informations || msg.actorInfos);
                            if (inf && inf.questFlag) {
                                const sid = inf.contextualId != null ? inf.contextualId : inf.id;
                                if (sid != null) {
                                    window.__mapQuestFlags = window.__mapQuestFlags || {};
                                    window.__mapQuestFlags[sid] = inf.questFlag;
                                    window.__mapQuestFlags[Number(sid)] = inf.questFlag;
                                }
                            }
                        } catch (eG) {}
                    });
                } catch (eShow) {}
                // Incoming names too: a dialog that never opens and a map change
                // that never lands both look like "nothing happened" from the
                // snapshot, and the server's answer (or its absence) is the only
                // difference. Names plus a few scalar fields, bounded.
                try {
                    if (!cm.__agentInWrapped && typeof cm.emit === 'function') {
                        const cmIn = window.__agentIncomingRing
                            || (window.__agentIncomingRing = []);
                        const origEmit = cm.emit;
                        cm.emit = function (name) {
                            try {
                                const row = { at: Date.now(), name: String(name) };
                                let a = arguments[1];
                                if (a && typeof a === 'object') {
                                    row.keys = Object.keys(a).slice(0, 8);
                                    // Protocol message name for message-shaped payloads
                                    // (emit name is often 'data'). Bounded scalars only.
                                    if (typeof a._messageType === 'string') {
                                        row.messageType = a._messageType;
                                    }
                                }
                                cmIn.push(row);
                                if (cmIn.length > 80) cmIn.splice(0, cmIn.length - 60);
                                // The battle log the outcome row needs. The client's
                                // own stack is cleared at fight end, so the numbers
                                // have to be copied as each fight message arrives.
                                const fightRing = window.__agentBattleRing
                                    || (window.__agentBattleRing = []);
                                const ringPush = function(row) {
                                    if (!row || row.at_action == null) return;
                                    const sigs = window.__agentBattleSigs || (window.__agentBattleSigs = {});
                                    const sig = [row.type, row.at_action, row.source, row.target,
                                                 row.spell, row.loss, row.value, row.delta, row.amount].join('|');
                                    if (sigs[sig]) return;
                                    sigs[sig] = 1;
                                    fightRing.push(row);
                                    if (fightRing.length > 900) fightRing.splice(0, fightRing.length - 800);
                                };
                                const rowName = String(name);
                                const payloadType = (a && typeof a === 'object'
                                    && typeof a._messageType === 'string') ? a._messageType : null;
                                if (/^Game(Action)?Fight/.test(rowName)
                                        || (payloadType && /^Game(Action)?Fight/.test(payloadType))) {
                                    const fightRow = _agentBattleRow(a, payloadType || rowName);
                                    if (fightRow) ringPush(fightRow);
                                } else if (/sequence/i.test(rowName)
                                        && a && typeof a === 'object') {
                                    // Sequence batches carry the actions; expand them
                                    // so the tap is not blind to every damaging cast.
                                    const seq = a.sequence || a.messages || null;
                                    if (seq && typeof seq.length === 'number') {
                                        for (let si = 0; si < seq.length; si++) {
                                            const smRaw = seq[si];
                                            const sm = (smRaw && smRaw.msg && typeof smRaw.msg === 'object')
                                                ? smRaw.msg : smRaw;
                                            if (!sm || typeof sm !== 'object') continue;
                                            const st = typeof sm._messageType === 'string'
                                                ? sm._messageType : null;
                                            if (!st || !/^Game(Action)?Fight/.test(st)) continue;
                                            const srow = _agentBattleRow(sm, st);
                                            if (srow) ringPush(srow);
                                        }
                                    }
                                }
                            } catch (e) {}
                            return origEmit.apply(cm, arguments);
                        };
                        cm.__agentInWrapped = true;
                    }
                } catch (e) {}
                // Per-type dispatch goes through gui.emit (the fight manager
                // re-emits every fight message by _messageType there, in
                // order), so tap that bus too: casts and damage rows cross it
                // exactly once even when the connection-manager emit name is
                // just "data" or a sequence batch the tap cannot expand.
                try {
                    const guiObj = window.gui;
                    if (guiObj && typeof guiObj.emit === 'function' && !guiObj.__agentFightWrapped) {
                        const origGuiEmit = guiObj.emit;
                        guiObj.emit = function(guiName) {
                            try {
                                if (/^Game(Action)?Fight/.test(String(guiName))) {
                                    const grow = _agentBattleRow(arguments[1], String(guiName));
                                    if (grow && grow.at_action != null) {
                                        const ring = window.__agentBattleRing || (window.__agentBattleRing = []);
                                        const sigs = window.__agentBattleSigs || (window.__agentBattleSigs = {});
                                        const sig = [grow.type, grow.at_action, grow.source, grow.target,
                                                   grow.spell, grow.loss, grow.value, grow.delta, grow.amount].join('|');
                                        if (!sigs[sig]) {
                                            sigs[sig] = 1;
                                            ring.push(grow);
                                            if (ring.length > 900) ring.splice(0, ring.length - 800);
                                        }
                                    }
                                }
                            } catch (eGui) {}
                            return origGuiEmit.apply(guiObj, arguments);
                        };
                        guiObj.__agentFightWrapped = true;
                    }
                } catch (e) {}
                // A fight message stack is bounded and the end message clears it;
                // polling every 250 ms copies action rows out while they still
                // exist, independent of which dispatcher the sequence used.
                try {
                    if (!window.__agentBattleHarvestTimer) {
                        window.__agentBattleHarvestTimer = setInterval(function () {
                            try { _agentHarvestStack(); } catch (eHt) {}
                        }, 250);
                    }
                } catch (e) {}
                try {
                    cm.on('GameMapNoMovementMessage', function (msg) {
                        window.__agentLastMapNoMove = { at: Date.now(),
                            cell: msg && (msg.cellId != null ? msg.cellId : msg.cell),
                            map: msg && msg.mapId };
                    });
                } catch (e) {}
                // Fight challenges: the client receives ChallengeInfoMessage when a
                // challenge is rolled and ChallengeResultMessage when it resolves.
                // Nothing read them, so the AI could not even know a challenge
                // existed. The fields are the bundle's own (`_name`, `_description`,
                // `dropBonus`, `xpBonus`, `_points`, `targetId`); `%1` in the raw
                // description is the target fighter's name.
                try {
                    if (!cm.__agentChallengeWrapped) {
                        cm.__agentChallengeWrapped = true;
                        const chMap = window.__agentChallenges || (window.__agentChallenges = {});
                        cm.on('ChallengeInfoMessage', function (msg) {
                            try {
                                if (!msg || msg.challengeId == null) return;
                                const cid = Number(msg.challengeId);
                                chMap[cid] = {
                                    id: cid,
                                    name: typeof msg._name === 'string' ? msg._name
                                        : (typeof msg.name === 'string' ? msg.name : null),
                                    description: typeof msg._description === 'string' ? msg._description
                                        : (typeof msg.description === 'string' ? msg.description : null),
                                    target_id: msg.targetId != null ? Number(msg.targetId) : null,
                                    drop_bonus: msg.dropBonus != null ? Number(msg.dropBonus) : null,
                                    xp_bonus: msg.xpBonus != null ? Number(msg.xpBonus) : null,
                                    points: msg._points != null ? Number(msg._points) : null,
                                    success: null,
                                    at: Date.now()
                                };
                                window.__agentLastChallenge = chMap[cid];
                            } catch (eCh) {}
                        });
                        cm.on('ChallengeResultMessage', function (msg) {
                            try {
                                if (!msg || msg.challengeId == null) return;
                                const cid = Number(msg.challengeId);
                                const row = chMap[cid] || (chMap[cid] = {
                                    id: cid, name: null, description: null,
                                    target_id: null, drop_bonus: null,
                                    xp_bonus: null, points: null });
                                row.success = !!msg.success;
                                row.result_at = Date.now();
                                window.__agentLastChallenge = row;
                            } catch (eChr) {}
                        });
                        cm.on('GameFightStartMessage', function () {
                            // A new fight rolls new challenges; the previous fight's
                            // results must not leak into this one. Clear in place so
                            // every closure above keeps the same object.
                            for (const ck in chMap) {
                                if (Object.prototype.hasOwnProperty.call(chMap, ck)) delete chMap[ck];
                            }
                        });
                    }
                } catch (e) {}

                cm.on('GameFightTurnStartMessage', function(msg) {
                    // Any turn means placement is over. A cached placement
                    // replayed after this point is stale and would toggle
                    // ready in the middle of an already-running fight.
                    self.state.placement = null;
                    if (!self.isUserActor(msg.id)) return;
                    // Record my turn even while disabled, so enabling inside
                    // the window can still act instead of waiting a full round.
                    // While enabled, a repeated start for the same turn is
                    // ignored: a second driver would spend AP the server never
                    // authorised. TurnEnd (and fight end) release the flag.
                    if (self.state.myTurn && self.enabled) return;
                    self.state.myTurn = true;
                    self.state.turnStartedAt = Date.now();
                    self.state.lastTurnId = msg.id;
                    if (!self.enabled) return;
                    self.executeOptimalTurn(cm, msg.id);
                });

                cm.on('GameFightTurnEndMessage', function(msg) {
                    if (!self.isUserActor(msg.id)) return;
                    self.state.myTurn = false;
                    self.state.lastTurnId = null;
                });

                cm.on('GameFightEndMessage', function(msg) {
                    // The server's own verdict on the fight. Everything before this
                    // could only infer an outcome from HP after the board vanished,
                    // which cannot tell a win from a flee. Capture the message the
                    // client actually received, with the results entry for this
                    // character, so a fight can be proven from join to end.
                    try {
                        let liveFightId = null;
                        try {
                            const fmEnd = (window.gui && window.gui.fightManager)
                                || window.fightManager || null;
                            if (fmEnd && fmEnd.fightId != null) liveFightId = Number(fmEnd.fightId);
                        } catch (eFm) {}
                        const endResults = (msg && msg.results) || [];
                        let meId = null;
                        try { meId = window.gui.playerData.id; } catch (eId) {}
                        let mine = null;
                        const compact = [];
                        for (let ri = 0; ri < endResults.length; ri++) {
                            const rr = endResults[ri] || {};
                            if (String(rr.id) === String(meId)) mine = rr;
                            if (compact.length < 12) compact.push({
                                id: rr.id, alive: !!rr.alive,
                                xp: rr.xp != null ? rr.xp : null,
                                kamas: rr.kamas != null ? rr.kamas : null,
                                rewards: rr.rewards ? rr.rewards.length : 0
                            });
                        }
                        const msgFightId = msg && (msg.fightId != null ? msg.fightId : msg.fightID);
                        // Per-field guards: one failing enrichment must not lose
                        // the verdict record itself (measured: bare _challenges()
                        // here was out of scope and took the whole record with it).
                        let endChallenges = null;
                        let endBattleLog = null;
                        try {
                            endChallenges = (typeof window.__agentChallengeList === 'function')
                                ? window.__agentChallengeList() : null;
                        } catch (eCh) {}
                        try {
                            endBattleLog = (typeof window.__agentBattleLog === 'function')
                                ? window.__agentBattleLog(800) : null;
                        } catch (eBl) {}
                        window.__agentLastFightEnd = {
                            at: Date.now(),
                            fight_id: msgFightId != null ? Number(msgFightId) : liveFightId,
                            my_id: meId != null ? Number(meId) : null,
                            won: mine ? !!mine.alive : null,
                            results: compact,
                            duration: msg && msg.duration != null ? msg.duration : null,
                            keys: msg ? Object.keys(msg).slice(0, 16) : [],
                            // The challenge verdicts are resolved during the fight,
                            // not by this message; read the map the hooks filled.
                            challenges: endChallenges,
                            battle_log: endBattleLog
                        };
                    } catch (eEnd) {}
                    self.state.inFight = false;
                    self.state.myTurn = false;
                    self.state.placement = null;
                    self.state.readied = false;
                    self.state.readying = false;
                    self.state.lastTurnId = null;
                    try { self.closeFight(); } catch(e) {
                        console.log('[FarmBot] closeFight failed: ' + e);
                    }
                });
            },

            // Placement is two messages, not an option toggle. The previous handler
            // sent FIGHT_OPTION_SET_CLOSED (option 2) plus a *turn* ready, so with the
            // bot enabled the fight never even started: nobody picked a cell and nobody
            // pressed the real ready button. The live capture of a manual fight shows
            // the actual sequence: GameFightPlacementPositionRequestMessage then
            // GameFightReadyMessage.
            placeAndReady: function(msg) {
                if (this.state.readied || this.state.readying) return;
                this.state.readying = true;
                // The live message's position list has been an array in the
                // captures, but an array-like object here used to throw on
                // `.indexOf`; the throw skipped the ready send entirely and the
                // fight waited forever. Copy whatever is there into an array,
                // and ready even when no cell list is usable.
                const raw = (msg && (msg.positionsForChallengers
                    || msg.positions || msg.positionsForSpectators)) || [];
                const positions = [];
                try {
                    for (let i = 0; raw && i < raw.length; i++) positions.push(raw[i]);
                } catch (e) {}
                const am = window.actorManager
                    || (window.isoEngine && window.isoEngine.actorManager) || null;
                const ua = am && am.userActor;
                const current = ua && ua.cellId != null ? ua.cellId : null;
                let cell = null;
                if (positions.length) {
                    cell = positions.indexOf(current) !== -1 ? current : positions[0];
                } else {
                    cell = current;
                }
                // Always send the position, even when it equals the current cell.
                // The tutorial's placement step ends on the client's own
                // FIGHT_PLACEMENT_POSITION event, and readying without it left the
                // step ("Tap a red cell to position yourself") stuck with the fight
                // already readied under it.
                if (cell != null) {
                    this.sendPacket('GameFightPlacementPositionRequestMessage', { cellId: cell });
                }
                const self = this;
                setTimeout(function() {
                    const ok = self.sendPacket('GameFightReadyMessage', { isReady: true });
                    window.__agentLastFightReady = {
                        at: Date.now(), cell: cell, positions: positions.length,
                        sent: !!ok, error: ok ? null : (self.lastSendError || null)
                    };
                    if (ok) {
                        self.state.readied = true;
                        self.state.placement = null;
                    }
                    self.state.readying = false;
                }, 60);
            },

            // Turns are played with the client's own combat machinery, against the
            // character's real spell list. The old driver posted to a combat server on
            // 8892 that is not running and fell back to a hardcoded Cra spell (164),
            // which this character does not own: every turn was a wasted cast and a
            // pass. Nothing here assumes a class or a level.
            executeOptimalTurn: function(cm, fighterId) {
                const self = this;
                let steps = 0;
                const tick = function() {
                    if (!self.enabled || !self.state.myTurn) return;
                    if (steps++ >= 8 || Date.now() - (self.state.turnStartedAt || 0) > 20000) {
                        self._endFightTurn();
                        return;
                    }
                    const ctx = self._fightContext(fighterId);
                    if (!ctx) { self._endFightTurn(); return; }
                    if (!self._stillMyTurn(ctx)) return;
                    if (self._askBrain(ctx, fighterId, tick)) return;
                    self._localTick(ctx, fighterId, tick);
                };
                tick();
            },

            // The only authority for a fight action is the client's live turn
            // owner. The action may arrive from the HTTP brain after the local
            // turn state was set, or after the server ended the turn.
            _stillMyTurn: function(ctx) {
                try {
                    if (!this.enabled || !this.state.myTurn || !ctx) return false;
                    const fm = window.gui && window.gui.fightManager;
                    if (!fm) return false;
                    const current = fm.currentFighterId;
                    return current != null && String(current) === String(ctx.myId);
                } catch (e) { return false; }
            },

            _localTick: function(ctx, fighterId, tick) {
                const self = this;
                if (!self._stillMyTurn(ctx)) return;
                let action = null;
                try {
                    action = self._planFightAction(ctx);
                } catch (e) {
                    window.__agentLastFightTurnError = {
                        at: Date.now(), stage: 'plan', error: String(e) };
                    self._endFightTurn();
                    return;
                }
                if (!action) { self._endFightTurn(); return; }
                self._executeAction(ctx, action, tick, fighterId, null);
            },

            // Ask the local policy API for one grounded action. The page sends
            // the live fight.state (the same payload the planner uses), so the
            // server binds the current level, spells and enemies; nothing about
            // the character is cached. The local heuristic is the fallback when
            // the server is down, slow or cannot express the policy's intent.
            _askBrain: function(ctx, fighterId, tick) {
                const self = this;
                const url = window.__agentFightBrain;
                if (!url || typeof fetch !== 'function') return false;
                if (self._brainDownAt && Date.now() - self._brainDownAt < 30000) return false;
                let state = null;
                try {
                    if (typeof window.__agentDirective === 'function') {
                        let raw = window.__agentDirective({ tool: 'fight.state' });
                        const parsed = typeof raw === 'string' ? JSON.parse(raw) : raw;
                        if (parsed && parsed.ok && parsed.data) state = parsed.data;
                    }
                } catch (e) {}
                if (!state || !state.in_fight) return false;
                // A turn with no enemy left cannot be advised. The brain refuses exactly these
                // boards with the contract error `no_live_enemies` -- 15 of the 135 own-turn
                // snapshots recorded live (ARCH_REASSESSMENT.md §L.26, task #66) -- so the ask is a
                // round trip, a beam search and a refusal. Returning false is the exit the
                // fight-over case already takes: the caller falls through to the local tick, so
                // nothing can stall on this. The predicate mirrors the brain's own definition
                // (team other than "player", still alive, still on its feet) and is pinned
                // headlessly by tools/test_fight_state_fields.js.
                let liveEnemy = false;
                (state.fighters || []).forEach(function (f) {
                    if (f && f.team === 'enemy' && f.alive !== false && Number(f.hp) > 0) {
                        liveEnemy = true;
                    }
                });
                if (!liveEnemy) return false;
                let done = false;
                const finish = function(action, meta, error) {
                    if (done) return;
                    done = true;
                    if (!self._stillMyTurn(ctx)) return;
                    window.__agentLastFightBrain = {
                        at: Date.now(), ok: !error && !!action, action: action || null,
                        policy: meta || null, error: error || null
                    };
                    if (action) self._executeAction(ctx, action, tick, fighterId, meta);
                    else self._localTick(ctx, fighterId, tick);
                };
                try {
                    const controller = (typeof AbortController !== 'undefined')
                        ? new AbortController() : null;
                    const timer = controller ? setTimeout(function() {
                        try { controller.abort(); } catch (e) {}
                    }, 4000) : null;
                    fetch(url.replace(/\/$/, '') + '/v1/combat/decide', {
                        method: 'POST',
                        headers: window.__DOFUS_LOCAL_AUTH
                            ? { 'Content-Type': 'application/json', 'Authorization': window.__DOFUS_LOCAL_AUTH }
                            : { 'Content-Type': 'application/json' },
                        body: JSON.stringify(state),
                        signal: controller ? controller.signal : undefined
                    }).then(function(response) {
                        return response.json();
                    }).then(function(reply) {
                        if (timer) clearTimeout(timer);
                        if (reply && reply.ok && reply.action) {
                            finish(reply.action, reply.policy || null, null);
                        } else {
                            finish(null, reply && reply.policy ? reply.policy : null,
                                (reply && (reply.reason || reply.error)) || 'no action');
                        }
                    }).catch(function(error) {
                        if (timer) clearTimeout(timer);
                        self._brainDownAt = Date.now();
                        finish(null, null, String(error));
                    });
                } catch (e) {
                    finish(null, null, String(e));
                }
                return true;
            },

            _executeAction: function(ctx, action, tick, fighterId, meta) {
                const self = this;
                if (!self._stillMyTurn(ctx)) return;
                if (!action || action.type === 'pass') {
                    // A pass with MP left is the policy declining to walk. The local
                    // planner still owns movement, so try it before ending the turn;
                    // without this every turn with an out-of-range target was skipped.
                    if (ctx && ctx.mp > 0 && ctx.enemies && ctx.enemies.length) {
                        if (typeof window !== 'undefined') window.__agentLastFightFallback = {
                            at: Date.now(), why: 'policy_pass', mp: ctx.mp,
                            enemies: ctx.enemies.length };
                        self._localTick(ctx, fighterId, tick);
                        return;
                    }
                    self._endFightTurn(); return;
                }
                try {
                    if (action.type === 'cast') {
                        let usable = false;
                        try { usable = !!(ctx.fm && typeof ctx.fm.canCastThisSpell === 'function' && ctx.fm.canCastThisSpell(ctx.myId, action.spellId)); } catch (e) {}
                        if (!usable) { self._localTick(ctx, fighterId, tick); return; }
                        // The policy plans casts, not walks: executing a cast the
                        // client's own range check refuses spends the 8-step budget
                        // re-sending the same refused action, and the turn ends with
                        // full MP. Fall back to the local planner, which either casts
                        // something that reaches or walks toward the target.
                        let spellObj = null;
                        try {
                            spellObj = ctx.spells[String(action.spellId)]
                                || ctx.spells[action.spellId] || null;
                        } catch (e) {}
                        let targetCell = action.cell != null ? action.cell : null;
                        if (targetCell == null && action.targetId != null) {
                            for (let ei = 0; ei < ctx.enemies.length; ei++) {
                                if (String(ctx.enemies[ei].id) === String(action.targetId)) {
                                    targetCell = ctx.enemies[ei].cell; break;
                                }
                            }
                        }
                        if (spellObj && targetCell != null) {
                            let reaches = true;
                            try { reaches = self._spellReaches(ctx, spellObj, targetCell); }
                            catch (e) { reaches = true; }
                            if (!reaches) {
                                if (typeof window !== 'undefined') window.__agentLastFightFallback = {
                                    at: Date.now(), why: 'out_of_range', spell: action.spellId,
                                    target: action.targetId, cell: targetCell,
                                    my_cell: ctx.myCell, mp: ctx.mp };
                                self._localTick(ctx, fighterId, tick);
                                return;
                            }
                        }
                        window.__agentLastFightTurn = { at: Date.now(), action: 'cast',
                            spell: action.spellId, target: action.targetId,
                            cell: action.cell, brain: meta || action.brain || null };
                        // A teleport or a self buff targets a cell, not a
                        // fighter; the target form has no id to send. Damage
                        // and heal casts keep the target form.
                        try {
                            if (action.cell != null
                                && (action.targetId == null || action.targetId === ctx.myId)) {
                                if (typeof ctx.fm.castSpell === 'function') {
                                    ctx.fm.castSpell(action.spellId, action.cell, ctx.myId);
                                } else if (typeof ctx.fm.castSpellOnTarget === 'function') {
                                    ctx.fm.castSpellOnTarget(action.spellId, action.cell, ctx.myId);
                                }
                            } else {
                                if (typeof ctx.fm.castSpellOnTarget === 'function') {
                                    ctx.fm.castSpellOnTarget(action.spellId, action.targetId, ctx.myId);
                                } else if (typeof ctx.fm.castSpell === 'function') {
                                    ctx.fm.castSpell(action.spellId, action.cell != null ? action.cell : action.targetId, ctx.myId);
                                }
                            }
                        } catch (eCast) {}
                        setTimeout(tick, 450);
                        return;
                    }
                    if (action.type === 'move') {
                        let path = action.path;
                        if ((!path || !path.length) && ctx.iso
                            && typeof ctx.iso._displayPathInFight === 'function') {
                            const found = ctx.iso._displayPathInFight(action.cell);
                            path = found && found.reachable;
                        }
                        let mapId = (ctx.iso && ctx.iso.mapRenderer && ctx.iso.mapRenderer.map)
                            ? ctx.iso.mapRenderer.map.id : null;
                        if (mapId == null || !path || !path.length) {
                            self._localTick(ctx, fighterId, tick);
                            return;
                        }
                        // displayPathInFight returns the steps after the actor's own
                        // cell; the bundle's _tapFight runs `w.unshift(c)` before
                        // compressPath. Without that start cell every key is shifted
                        // by one and the server ignores the request.
                        if (path[0] !== ctx.myCell) path = [ctx.myCell].concat(path);
                        const compressed = self._compressPath(path);
                        window.__agentLastFightTurn = { at: Date.now(), action: 'move',
                            cell: action.cell, path_len: path.length,
                            path: path.slice(0, 16), keys: compressed.slice(0, 16),
                            brain: meta || action.brain || null };
                        self.sendPacket('GameMapMovementRequestMessage', {
                            keyMovements: compressed, mapId: mapId });
                        setTimeout(tick, 700);
                        return;
                    }
                } catch (e) {
                    window.__agentLastFightTurnError = {
                        at: Date.now(), stage: 'act', error: String(e) };
                }
                self._endFightTurn();
            },

            _endFightTurn: function() {
                this.state.myTurn = false;
                try {
                    const fm = window.gui && window.gui.fightManager;
                    if (fm && typeof fm.finishTurn === 'function') { fm.finishTurn(); return; }
                } catch (e) {}
                this.sendPacket('GameFightTurnFinishMessage', { isAfk: false });
            },

            _fightContext: function(fighterId) {
                const gui = window.gui || {};
                const fm = gui.fightManager || null;
                const pd = gui.playerData || null;
                const iso = window.isoEngine || null;
                const am = window.actorManager || (iso && iso.actorManager) || null;
                if (!fm || !pd || !am) return null;
                const chars = pd.characters || {};
                const myId = chars.controlledCharacterId != null
                    ? chars.controlledCharacterId : fighterId;
                const me = am.getActor ? am.getActor(myId) : null;
                const myCell = me && me.cellId != null ? me.cellId
                    : (pd.position && pd.position.cell != null ? pd.position.cell : null);
                const controlled = chars.getControlledCharacter ? chars.getControlledCharacter() : null;
                const stats = (controlled && controlled.characteristics) || {};
                // Action and movement points from the two places the client actually keeps
                // them, not from the constants this function used to fall back to. The
                // fighter's own stats bag is authoritative during a turn (`actionPoints`,
                // refilled to `maxActionPoints` on turn confirm); the character sheet mirrors
                // it into `actionPointsCurrent` for controllable fighters only. Assuming 6 AP
                // and 3 MP was not neutral: it let the fallback offer spells the client would
                // refuse for want of AP, and capped the walk at the wrong distance. Which
                // source answered is carried out so a live turn shows whether either exists on
                // this build rather than silently trusting the guess.
                let fighterBag = null;
                try {
                    const selfFighter = fm.getFighter ? fm.getFighter(myId) : null;
                    fighterBag = (selfFighter && selfFighter.data && selfFighter.data.stats) || null;
                } catch (e) {}
                let ap = null, mp = null, apFrom = null, mpFrom = null;
                if (fighterBag && fighterBag.actionPoints != null) {
                    ap = Number(fighterBag.actionPoints); apFrom = 'fighter';
                } else if (stats.actionPointsCurrent != null) {
                    ap = Number(stats.actionPointsCurrent); apFrom = 'sheet';
                } else if (fighterBag && fighterBag.maxActionPoints != null) {
                    ap = Number(fighterBag.maxActionPoints); apFrom = 'fighterMax';
                }
                if (fighterBag && fighterBag.movementPoints != null) {
                    mp = Number(fighterBag.movementPoints); mpFrom = 'fighter';
                } else if (stats.movementPointsCurrent != null) {
                    mp = Number(stats.movementPointsCurrent); mpFrom = 'sheet';
                } else if (fighterBag && fighterBag.maxMovementPoints != null) {
                    mp = Number(fighterBag.maxMovementPoints); mpFrom = 'fighterMax';
                }
                if (ap == null || isNaN(ap)) { ap = 6; apFrom = 'assumed'; }
                if (mp == null || isNaN(mp)) { mp = 3; mpFrom = 'assumed'; }
                const spells = (controlled && controlled.spellData
                    && controlled.spellData.getSpellListDependingOnGameMode)
                    ? controlled.spellData.getSpellListDependingOnGameMode() : {};
                const enemies = [];
                const ids = (typeof am.getActorsIDList === 'function') ? am.getActorsIDList() : [];
                for (let i = 0; i < ids.length; i++) {
                    let id = ids[i];
                    if (id === myId) continue;
                    const a = am.getActor(id);
                    if (!a || a.cellId == null || a.isDead) continue;
                    let f = null;
                    try { f = (typeof a.getFighter === 'function') ? a.getFighter() : null; } catch (e) {}
                    if (!f) continue;
                    if (f.data && f.data.alive === false) continue;
                    let onTeam = false;
                    try { onTeam = !!fm.isFighterOnUsersTeam(id); } catch (e) {}
                    if (onTeam) continue;
                    const st = (f.data && f.data.stats) || {};
                    enemies.push({ id: id, cell: a.cellId,
                        hp: st.lifePoints != null ? st.lifePoints : 1 });
                }
                let fighterStates = [];
                try {
                    const selfF = fm.getFighter ? fm.getFighter(myId) : null;
                    fighterStates = (selfF && selfF.states) || [];
                } catch (e) {}
                return { fm: fm, iso: iso, am: am, myId: myId, myCell: myCell,
                    ap: ap, mp: mp, ap_source: apFrom, mp_source: mpFrom,
                    spells: spells, enemies: enemies, states: fighterStates };
            },

            // A spell is worth casting at an enemy only if it actually damages. Buffs
            // and heals share the same list, and the effect instances the client uses
            // for its tooltips know the difference. Weapon attacks have no spellLevel,
            // but they are damage by definition.
            // Expected damage of one cast, from the spell level's own effect
            // dice -- the same (min+max)/2 read the advisor diagnostics use.
            // Weapon spells carry their damage outside spellLevel.effects in
            // this build, so they estimate 0 and rank below readable damage
            // spells (see the candidate sort in _planFightAction).
            _spellDamageEstimate: function(spell) {
                try {
                    const lvl = spell && spell.spellLevel;
                    if (!lvl || !lvl.effects) return 0;
                    const rawDamage = [82, 85, 86, 87, 88, 89, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100];
                    let total = 0;
                    for (let i = 0; i < lvl.effects.length; i++) {
                        const e = lvl.effects[i] || {};
                        if (rawDamage.indexOf(Number(e.effectId)) === -1) continue;
                        total += ((Number(e.diceNum) || 0) + (Number(e.diceSide) || 0)) / 2;
                    }
                    return total;
                } catch (err) { return 0; }
            },

            _damageSpell: function(spell) {
                if (!spell) return false;
                try {
                    if (typeof spell.isWeapon === 'function' && spell.isWeapon()) return true;
                } catch (e) {}
                const lvl = spell.spellLevel;
                if (!lvl || !lvl.effects || !lvl.effects.length) return false;
                const prefix = (typeof spell.getSpellLevelId === 'function')
                    ? spell.getSpellLevelId() : null;
                const rawDamage = [82, 85, 86, 87, 88, 89, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100];
                for (let i = 0; i < lvl.effects.length; i++) {
                    const inst = (spell.effectInstances && prefix != null)
                        ? spell.effectInstances[prefix + '-effects-' + i] : null;
                    if (inst && typeof inst.isDamageEffect === 'function') {
                        try { if (inst.isDamageEffect()) return true; } catch (e) {}
                        continue;
                    }
                    const eid = (lvl.effects[i] || {}).effectId;
                    if (rawDamage.indexOf(eid) !== -1) return true;
                }
                return false;
            },

            // Pandawa spells need the Boozer state, and the client's own legality
            // gate (`canCastThisSpell`) refuses them without it. Effects 950-952
            // are the state family and carry the state id in `value`; that is what
            // makes "cast the enabler first" readable from the live spell data
            // instead of being hardcoded per class.
            _spellStates: function(spell) {
                const prop = function(name) {
                    try {
                        const v = spell.getProperty ? spell.getProperty(name) : null;
                        return v && v.length ? v : [];
                    } catch (e) { return []; }
                };
                const grants = [];
                try {
                    const fx = (spell.spellLevel && spell.spellLevel.effects) || [];
                    for (let i = 0; i < fx.length; i++) {
                        const e = fx[i] || {};
                        const eid = Number(e.effectId);
                        if (eid !== 950 && eid !== 951 && eid !== 952) continue;
                        const state = e.value != null ? Number(e.value) : Number(e.diceNum);
                        if (state) grants.push(state);
                    }
                } catch (e) {}
                return { required: prop('statesRequired'),
                    forbidden: prop('statesForbidden'), grants: grants };
            },

            _spellDescriptor: function(spell) {
                const prop = function(name, fallback) {
                    try {
                        const v = spell.getProperty ? spell.getProperty(name) : null;
                        return v != null ? v : (fallback !== undefined ? fallback : null);
                    } catch (e) { return fallback !== undefined ? fallback : null; }
                };
                return {
                    spellId: spell.id,
                    castInDiagonal: prop('castInDiagonal'),
                    castInLine: prop('castInLine'),
                    castTestLos: prop('castTestLos'),
                    minRange: prop('minRange'),
                    range: prop('range'),
                    apCost: prop('apCost', spell.level),
                    needFreeCell: prop('needFreeCell'),
                    needFreeTrapCell: prop('needFreeTrapCell'),
                    needTakenCell: prop('needTakenCell'),
                    name: (typeof spell.getName === 'function') ? spell.getName() : null
                };
            },

            // Range, line/diagonal restrictions and line of sight are the client's own
            // rules: setCurrentSpell + displaySpellRange is exactly what the spell bar
            // does, and isOutsight then answers for one cell. Geometry is only a
            // fallback for when the renderer is not ready.
            _spellReaches: function(ctx, spell, targetCell) {
                const iso = ctx.iso;
                const desc = this._spellDescriptor(spell);
                if (iso && typeof iso.setCurrentSpell === 'function'
                    && typeof iso.displaySpellRange === 'function'
                    && typeof iso.isOutsight === 'function'
                    && iso.mapRenderer && iso.mapRenderer.map && iso.mapRenderer.map.cells) {
                    const actor = ctx.am.getActor ? ctx.am.getActor(ctx.myId) : null;
                    if (actor && !actor.isDead) {
                        try {
                            iso.setCurrentSpell(desc);
                            iso.displaySpellRange(ctx.myId);
                            return !iso.isOutsight(targetCell);
                        } catch (e) {}
                    }
                }
                if (ctx.myCell == null) return false;
                const dist = this._cellDistance(ctx.myCell, targetCell);
                const min = desc.minRange || 0;
                const max = desc.range == null ? 63 : desc.range;
                if (dist < min || dist > max) return false;
                if (desc.castInLine || desc.castInDiagonal) {
                    const a = this._cellPoint(ctx.myCell), b = this._cellPoint(targetCell);
                    const line = (a.x === b.x || a.y === b.y);
                    const diag = Math.abs(a.x - b.x) === Math.abs(a.y - b.y);
                    if (desc.castInLine && desc.castInDiagonal) {
                        if (!line && !diag) return false;
                    } else if (desc.castInLine && !line) return false;
                    else if (desc.castInDiagonal && !diag) return false;
                }
                return true;
            },

            _planFightAction: function(ctx) {
                if (ctx.myCell == null) return null;
                const candidates = [];
                const stateBlocked = [];
                const states = ctx.states || [];
                for (const k in ctx.spells) {
                    if (!Object.prototype.hasOwnProperty.call(ctx.spells, k)) continue;
                    const sid = parseInt(k, 10);
                    if (isNaN(sid)) continue;
                    const spell = ctx.spells[k];
                    if (!this._damageSpell(spell)) continue;
                    let usable = false;
                    try { usable = !!(ctx.fm && typeof ctx.fm.canCastThisSpell === 'function' && ctx.fm.canCastThisSpell(ctx.myId, sid)); } catch (e) {}
                    if (!usable) {
                        // Distinguish "this spell is broken" from "this spell waits
                        // for a state": only the second is fixable this turn.
                        const st = this._spellStates(spell);
                        if (st.required && st.required.length) {
                            const missing = [];
                            for (let rq = 0; rq < st.required.length; rq++) {
                                if (states.indexOf(st.required[rq]) < 0) {
                                    missing.push(st.required[rq]);
                                }
                            }
                            if (missing.length) {
                                stateBlocked.push({ id: sid, missing: missing });
                            }
                        }
                        continue;
                    }
                    const desc = this._spellDescriptor(spell);
                    const cost = desc.apCost != null ? desc.apCost : 1;
                    // Spend only what the client says is left. `canCastThisSpell` above is
                    // the game's own legality gate; this removes only the candidates that
                    // would still be refused for want of action points, and it stands aside
                    // when AP is an assumption rather than a reading -- an invented budget
                    // must not be able to veto a real spell.
                    if (ctx.ap_source !== 'assumed' && cost > ctx.ap) continue;
                    const dmg = (typeof this._spellDamageEstimate === 'function'
                        ? this._spellDamageEstimate(spell) : 0);
                    candidates.push({ id: sid, spell: spell, cost: cost, dmg: dmg });
                }
                // Rank by damage per AP, not raw cost: measured live, the old
                // cost-descending order picked the 4AP/~13-damage weapon spell
                // over 3AP/~45-damage Deviousness every turn -- roughly 4x less
                // damage for more AP. Unknown-damage spells (weapon profiles
                // estimate 0 here) fall below every readable damage spell.
                candidates.sort(function(a, b) {
                    const da = a.dmg / Math.max(1, a.cost);
                    const db = b.dmg / Math.max(1, b.cost);
                    return (db - da) || (b.dmg - a.dmg) || (b.cost - a.cost);
                });
                const enemies = ctx.enemies.slice().sort(function(a, b) { return a.hp - b.hp; });
                // Unlock first. The enabler costs a point or two and turns a
                // hammer-only turn into a 20-damage spell next tick; casting the
                // weapon because it happens to reach keeps the good spells locked
                // for the whole fight. `canCastThisSpell` refuses a second cast
                // while the enabler's cooldown runs, so this cannot loop.
                if (stateBlocked.length) {
                    const unlock = this._planStateEnabler(ctx, stateBlocked);
                    if (unlock) return unlock;
                }
                for (let e = 0; e < enemies.length; e++) {
                    for (let s = 0; s < candidates.length; s++) {
                        if (this._spellReaches(ctx, candidates[s].spell, enemies[e].cell)) {
                            return { type: 'cast', spellId: candidates[s].id,
                                targetId: enemies[e].id, cell: enemies[e].cell };
                        }
                    }
                }
                if (ctx.mp > 0 && enemies.length) return this._planFightMove(ctx, enemies);
                if (typeof window !== 'undefined') window.__agentLastFightPlan = {
                    at: Date.now(), my_cell: ctx.myCell,
                    mp: ctx.mp, ap: ctx.ap, mp_source: ctx.mp_source,
                    ap_source: ctx.ap_source, candidates: candidates.length,
                    state_blocked: stateBlocked.map(function (x) {
                        return { id: x.id, missing: x.missing };
                    }),
                    enemies: enemies.map(function (e) {
                        return { id: e.id, cell: e.cell, hp: e.hp };
                    }),
                    reason: ctx.mp > 0 ? 'no_move' : 'no_mp' };
                return null;
            },

            // The first castable spell whose state effects include a state that a
            // blocked damage spell is waiting for.
            _planStateEnabler: function(ctx, blocked) {
                for (const k in ctx.spells) {
                    if (!Object.prototype.hasOwnProperty.call(ctx.spells, k)) continue;
                    const sid = parseInt(k, 10);
                    if (isNaN(sid)) continue;
                    const spell = ctx.spells[k];
                    const st = this._spellStates(spell);
                    if (!st.grants.length) continue;
                    let wanted = false;
                    for (let b = 0; b < blocked.length && !wanted; b++) {
                        for (let m = 0; m < blocked[b].missing.length; m++) {
                            if (st.grants.indexOf(blocked[b].missing[m]) >= 0) {
                                wanted = true; break;
                            }
                        }
                    }
                    if (!wanted) continue;
                    let usable = false;
                    try { usable = !!(ctx.fm && typeof ctx.fm.canCastThisSpell === 'function' && ctx.fm.canCastThisSpell(ctx.myId, sid)); } catch (e) {}
                    if (!usable) continue;
                    if (typeof window !== 'undefined') window.__agentLastFightStateEnabler = {
                        at: Date.now(), spell: sid, grants: st.grants,
                        unlocks: blocked.map(function (x) { return x.id; }) };
                    return { type: 'cast', spellId: sid,
                        targetId: ctx.myId, cell: ctx.myCell };
                }
                return null;
            },

            // Walk towards the nearest enemy using the client's fight pathfinder, so
            // MP cost, tackle and occupied cells are the game's answers, not guesses.
            _planFightMove: function(ctx, enemies) {
                const iso = ctx.iso;
                if (!iso || typeof iso._displayPathInFight !== 'function') return null;
                const self = this;
                let nearest = enemies[0];
                let bestDist = this._cellDistance(ctx.myCell, nearest.cell);
                for (let i = 1; i < enemies.length; i++) {
                    const d = this._cellDistance(ctx.myCell, enemies[i].cell);
                    if (d < bestDist) { bestDist = d; nearest = enemies[i]; }
                }
                const limit = Math.max(1, Math.min(ctx.mp, 6));
                // Standoff: with a castable ranged damage spell, prefer the
                // farthest reachable cell that stays in its range and at
                // least 2 cells from every enemy -- casting from there beats
                // walking face-to-face into melee every turn (measured live:
                // the approach walk ended adjacent, took free hits, and the
                // hammer outranked the ranged spell from there).
                let ranged = 0;
                try {
                    for (const k in ctx.spells) {
                        if (!Object.prototype.hasOwnProperty.call(ctx.spells, k)) continue;
                        const sp = ctx.spells[k];
                        if (!this._damageSpell(sp)) continue;
                        let usable2 = false;
                        try { usable2 = !!(ctx.fm && typeof ctx.fm.canCastThisSpell === 'function' && ctx.fm.canCastThisSpell(ctx.myId, parseInt(k, 10))); } catch (e2) {}
                        if (!usable2) continue;
                        const d2 = this._spellDescriptor(sp);
                        const rg = d2.range == null ? 0 : Number(d2.range);
                        const c2 = d2.apCost != null ? Number(d2.apCost) : 1;
                        if (rg > ranged && (ctx.ap_source === 'assumed' || c2 <= ctx.ap)) ranged = rg;
                    }
                } catch (e) {}
                if (ranged >= 3) {
                    let standBest = null;
                    let standDist = -1;
                    for (let cell = 0; cell < 560; cell++) {
                        if (cell === ctx.myCell) continue;
                        if (this._cellDistance(cell, ctx.myCell) > limit) continue;
                        let minD = 999;
                        for (let ei = 0; ei < enemies.length; ei++) {
                            const dd = this._cellDistance(cell, enemies[ei].cell);
                            if (dd < minD) minD = dd;
                        }
                        if (minD < 2 || minD > ranged) continue;
                        try {
                            if (typeof ctx.am.getActorsOnCell === 'function'
                                && ctx.am.getActorsOnCell(cell).length > 0) continue;
                        } catch (e) {}
                        let path = null;
                        try { path = iso._displayPathInFight(cell); } catch (e) {}
                        if (!path || !path.reachable || path.reachable.indexOf(cell) === -1) continue;
                        if (path.costMP != null && path.costMP > ctx.mp) continue;
                        if (minD > standDist) { standDist = minD; standBest = { cell: cell, path: path.reachable }; }
                    }
                    if (standBest) {
                        if (typeof window !== 'undefined') window.__agentLastFightMove = {
                            at: Date.now(), my_cell: ctx.myCell,
                            mp: ctx.mp, mp_source: ctx.mp_source, nearest: nearest.cell,
                            best_dist: standDist, tried: 0, reachable: 0,
                            chosen: standBest.cell, standoff: ranged };
                        return { type: 'move', cell: standBest.cell, path: standBest.path };
                    }
                }
                let best = null;
                let tried = 0, reachable = 0;
                for (let cell = 0; cell < 560; cell++) {
                    if (cell === ctx.myCell) continue;
                    if (this._cellDistance(cell, ctx.myCell) > limit) continue;
                    const dist = this._cellDistance(cell, nearest.cell);
                    if (dist >= bestDist) continue;
                    try {
                        if (typeof ctx.am.getActorsOnCell === 'function'
                            && ctx.am.getActorsOnCell(cell).length > 0) continue;
                    } catch (e) {}
                    tried += 1;
                    let path = null;
                    try { path = iso._displayPathInFight(cell); } catch (e) {}
                    if (!path || !path.reachable || path.reachable.indexOf(cell) === -1) continue;
                    if (path.costMP != null && path.costMP > ctx.mp) continue;
                    reachable += 1;
                    best = { cell: cell, path: path.reachable };
                    bestDist = dist;
                }
                if (typeof window !== 'undefined') window.__agentLastFightMove = {
                    at: Date.now(), my_cell: ctx.myCell,
                    mp: ctx.mp, mp_source: ctx.mp_source, nearest: nearest.cell,
                    best_dist: bestDist, tried: tried, reachable: reachable,
                    chosen: best ? best.cell : null };
                return best ? { type: 'move', cell: best.cell, path: best.path } : null;
            },

            // Same grid the bundle uses (getMapPointFromCellId): cell ids are not
            // row-major, so distance computed on raw ids is meaningless.
            _cellPoint: function(cell) {
                const t = cell % 14 - Math.floor(cell / 28);
                return { x: t + 19, y: t + Math.floor(cell / 14) };
            },

            _cellDistance: function(a, b) {
                const pa = this._cellPoint(a), pb = this._cellPoint(b);
                return Math.abs(pa.x - pb.x) + Math.abs(pa.y - pb.y);
            },

            // The bundle's compressPath, verified against the live capture: cells
            // [316, 359] must encode to keyMovements [4412, 4455].
            _compressPath: function(path) {
                                const out = [];
                let prev = path[0];
                let lastDir = -1;
                let px;
                let py;
                for (let i = 0; i < path.length; i++) {
                                        const cell = path[i];
                    const p = this._cellPoint(cell);
                    let dir;
                    if (i === 0) dir = -1;
                    else if (p.y === py) dir = p.x > px ? 7 : 3;
                    else if (p.x === px) dir = p.y > py ? 1 : 5;
                    else if (p.x > px) dir = p.y > py ? 0 : 6;
                    else dir = p.y > py ? 2 : 4;
                    if (dir !== lastDir) { out.push(prev + (dir << 12)); lastDir = dir; }
                    prev = cell; px = p.x; py = p.y;
                }
                out.push(prev + (lastDir << 12));
                return out;
            },

            sendPacket: function(messageType, payload) {
                try {
                    if (window.dofus && window.dofus.connectionManager) {
                        window.dofus.connectionManager.sendMessage(messageType, payload);
                        window.__agentMarkActivity('packet');
                        this.lastSendError = null;
                        return true;
                    }
                    this.lastSendError = 'connectionManager unavailable';
                    return false;
                } catch (e) {
                    this.lastSendError = String(e);
                    return false;
                }
            },

            isUserActor: function(id) {
                // This used to read `playerData.character.id`. That field does not
                // exist in this client build — the bundle never reads a field off it
                // — so the condition was always false, the fallback below always ran,
                // and every actor in the fight counted as the player. Every
                // GameFightTurnStartMessage then looked like the player's own turn,
                // and executeOptimalTurn was handed the monster's id as the fighter to
                // plan for. The real path is
                // `playerData.characterBaseInformations.id`, the same object
                // `_agentSnapshot` reads.
                if (window.gui && window.gui.playerData && window.gui.playerData.characterBaseInformations) {
                    return window.gui.playerData.characterBaseInformations.id === id;
                }
                return false;
            }
        };

        FarmBot.init();
        window.__FarmBot = FarmBot;
        try {
            if (typeof window.__agentFightBrain === 'undefined') {
                try {
                    const _cfg = window.Config || {};
                    window.__agentFightBrain = _cfg.fightBrainUrl || 'http://127.0.0.1:8891';
                } catch (e) {
                    window.__agentFightBrain = 'http://127.0.0.1:8891';
                }
            }
        } catch (e) {}
    } catch(e) {}

    // 25b. Agent directive bus — driven by the C# AgentDirectiveBridge (127.0.0.1:8893),
    // which the Python agent (dofus-network/agent) POSTs to. window.__agentDirective
    // receives the raw envelope {id, ts, directive, tool, args, source} and returns a
    // JSON string; the host unwraps it and hands it back to the agent as the tool result,
    // so every directive lands in the trajectory recorder with a real outcome.
    try {
        // One build string for the page and for `debug.version`. A client that
        // was not fully restarted keeps the previous script, and the first
        // symptom is a fix that appears not to work; this makes that visible
        // in every recorded observation.
        window.__agentBuild = (window.buildVersion || (window.Config && window.Config.buildVersion)) ? (AGENT_BUILD + '+' + (window.buildVersion || window.Config.buildVersion)) : AGENT_BUILD;
        const _agentResult = function(ok, data, error) {
            return JSON.stringify({ ok: !!ok, data: data || null, error: error || null, at: Date.now() });
        };

        // Login cooldown. The client answers "Server busy" when the account still has a
        // session or the server is rate-limiting the address, and every press inside
        // that window re-arms it: a stop/relaunch five minutes apart, then a page reload
        // minutes later, each produced the same alert again. The alert text is the only
        // signal the page gets, so it is captured before the game's scripts run (this
        // script executes at document creation) and our own login and reload presses
        // refuse while it is fresh. The login screen's own retry loop is the game's code
        // and is not touched; what this stops is the agent adding attempts on top of it.
        const _LOGIN_BUSY_STORE = 'dofus.agent.loginBusy.v1';
        // A ten-minute window is not enough. Measured on dofus-05 (2026-10-28):
        // "Server busy" armed at 22:28:46, the press at the end of that window was
        // refused again at 22:39:28, and the same guest logged in at 23:50 after
        // ~70 quiet minutes. Consecutive refusals therefore buy longer quiet:
        // 10 min, then 60 min, then 3 h. The window is derived from the stored
        // refusal times, so a reload that drops the busy record cannot shorten it.
        const _LOGIN_BACKOFF_MS = [10 * 60 * 1000, 60 * 60 * 1000, 3 * 60 * 60 * 1000];
        const _loginBackoff = function(n) {
            const idx = Math.min(Math.max(Number(n) || 1, 1), _LOGIN_BACKOFF_MS.length) - 1;
            return _LOGIN_BACKOFF_MS[idx];
        };
        let _lastLoginPress = 0;
        const _LOGIN_FAIL_STORE = 'dofus.agent.loginFails.v1';
        const _LOGIN_FAIL_WINDOW_MS = 3 * 60 * 60 * 1000;
        // A refusal is only evidence while its burst is still open. Once the
        // longest single backoff has been served, the record decays: the retry
        // that follows it is a new incident and restarts the 10-min step.
        // Without this, two refusals an hour apart left the slot one press away
        // from a 3-hour lockout (live 2026-10-29: "Server busy" never cleared).
        const _LOGIN_FAIL_DECAY_MS = 60 * 60 * 1000;
        const _LOGIN_FAIL_LIMIT = 3;
        const _LOGIN_EXHAUST_MS = _LOGIN_BACKOFF_MS[2];
        // The refused popup stays on screen after its window expires and is not a
        // new press. Measured on dofus-05: the window ended at 22:38:46 and the
        // background-throttled text scan (one pass a minute) re-armed a fresh one at
        // 22:39:28 with nobody pressing. The signature is cleared by a real press,
        // by the popup leaving the screen, and by the fail window running out.
        const _LOGIN_POPUP_STORE = 'dofus.agent.loginPopup.v1';
        let _loginFails = [];
        try {
            const rawFails = window.localStorage && window.localStorage.getItem(_LOGIN_FAIL_STORE);
            const savedFails = rawFails ? JSON.parse(rawFails) : [];
            if (Object.prototype.toString.call(savedFails) === '[object Array]') {
                _loginFails = savedFails.filter(function (t) { return typeof t === 'number'; });
            }
        } catch (eFails) { _loginFails = []; }
        const _pruneLoginFails = function(now) {
            const kept = [];
            for (let i = 0; i < _loginFails.length; i++) {
                const t = Number(_loginFails[i]);
                if (!(now - t < _LOGIN_FAIL_WINDOW_MS)) continue;
                if (now - t >= _LOGIN_FAIL_DECAY_MS) continue;
                kept.push(t);
            }
            if (kept.length !== _loginFails.length) {
                _loginFails = kept;
                try {
                    window.localStorage && window.localStorage.setItem(
                        _LOGIN_FAIL_STORE, JSON.stringify(_loginFails));
                } catch (ePrune) {}
            }
            return kept;
        };
        const _noteLoginFail = function(reason) {
            const now = Date.now();
            _pruneLoginFails(now);
            _loginFails.push(now);
            try {
                window.localStorage && window.localStorage.setItem(
                    _LOGIN_FAIL_STORE, JSON.stringify(_loginFails));
            } catch (eStore) {}
            if (_loginFails.length >= _LOGIN_FAIL_LIMIT) {
                _loginBusy = { at: now, until: now + _loginBackoff(_loginFails.length),
                               text: 'login exhausted after ' + _loginFails.length
                                   + ' refused guest attempts: '
                                   + String(reason || '').slice(0, 90) };
                try {
                    window.localStorage && window.localStorage.setItem(
                        _LOGIN_BUSY_STORE, JSON.stringify(_loginBusy));
                } catch (e2) {}
                try {
                    window.sessionStorage
                        && window.sessionStorage.setItem('dfGuestTries', '5');
                } catch (e3) {}
                try {
                    console.log('[AgentGuard] guest login exhausted; backing off '
                                + Math.round(_loginBackoff(_loginFails.length) / 60000)
                                + ' minutes');
                } catch (e4) {}
            }
        };
        const _clearLoginFails = function() {
            if (!_loginFails.length && !_loginBusy) return;
            _loginFails = [];
            _loginBusy = null;
            try {
                window.localStorage && window.localStorage.removeItem(_LOGIN_FAIL_STORE);
                window.localStorage && window.localStorage.removeItem(_LOGIN_BUSY_STORE);
            } catch (e) {}
        };
        // A ban outlives the page that saw it. The auth service answers
        // 401 {"reason":"BAN"} once; the host's LOGIN_ERROR path then reloads the
        // page, which dropped both the popup and window.__dfLastAuth, so the next
        // snapshot said banned:false and the agent pressed login into a permanent
        // refusal. The verdict is persisted here, keyed by the guest login it
        // applies to. Only the login is copied -- never the guest password.
        const _LOGIN_BAN_STORE = 'dofus.agent.loginBan.v1';
        const _loginBanGuest = function() {
            try {
                const raw = window.localStorage && window.localStorage.getItem('dofus.1');
                const g = raw ? JSON.parse(raw)['all#guestAccount'] : null;
                return (g && g.login) ? String(g.login) : '';
            } catch (eGuest) { return ''; }
        };
        let _loginBanRecord = null;
        try {
            const rawBan = window.localStorage && window.localStorage.getItem(_LOGIN_BAN_STORE);
            const savedBan = rawBan ? JSON.parse(rawBan) : null;
            if (savedBan && savedBan.reason) _loginBanRecord = savedBan;
        } catch (eBanLoad) { _loginBanRecord = null; }
        const _clearLoginBan = function() {
            if (!_loginBanRecord) return;
            _loginBanRecord = null;
            try {
                window.localStorage && window.localStorage.removeItem(_LOGIN_BAN_STORE);
            } catch (eBanClear) {}
        };
        const _noteLoginBan = function(verdict) {
            const v = verdict || {};
            if (!v.banned) return false;
            const record = {
                guest_login: _loginBanGuest(),
                reason: String(v.reason || 'BAN').slice(0, 40),
                status: Number(v.status) || null,
                host: v.host ? String(v.host).slice(0, 80) : null,
                text: v.text ? String(v.text).slice(0, 160) : null,
                at: Number(v.at) || Date.now(),
                via: v.via ? String(v.via).slice(0, 40) : 'dom'
            };
            _loginBanRecord = record;
            try {
                window.localStorage && window.localStorage.setItem(
                    _LOGIN_BAN_STORE, JSON.stringify(record));
            } catch (eBanStore) {}
            return true;
        };
        const _readLoginBan = function() {
            if (!_loginBanRecord) return null;
            const guest = _loginBanGuest();
            // A different stored guest means the profile was re-armed with a new
            // identity, so the old verdict says nothing about this one. With no
            // guest stored -- the window between LOGIN_ERROR clearing the guest and
            // the next creation -- the record is the only surviving evidence.
            if (guest && _loginBanRecord.guest_login
                && guest !== _loginBanRecord.guest_login) {
                _clearLoginBan();
                return null;
            }
            return _loginBanRecord;
        };
        try {
            window.__dfNoteLoginBan = function(verdict) {
                try { return _noteLoginBan(verdict); } catch (eNote) { return false; }
            };
        } catch (eExposeBan) {}
        let _loginBusy = null;
        try {
            const rawBusy = window.localStorage && window.localStorage.getItem(_LOGIN_BUSY_STORE);
            const savedBusy = rawBusy ? JSON.parse(rawBusy) : null;
            if (savedBusy && Number(savedBusy.at) > 0) _loginBusy = savedBusy;
        } catch (e) { _loginBusy = null; }
        const _noteLoginBusy = function(text) {
            const msg = String(text == null ? '' : text);
            if (!/server\s*busy|accessDenied|too many|try again later|permanently banned/i.test(msg)) return false;
            // A second alert inside an already-running window is the host's 60s
            // reload re-pressing through the gap before the screen exists (measured
            // on dofus-03, 2026-10-28: 586s left, then a fresh 596s). Each extension
            // makes the lockout last forever, so the first alert owns the window.
            if (_loginCooldown()) {
                try {
                    console.log('[AgentGuard] login alert again inside the cooldown; '
                                + 'not extending the window');
                } catch (eKeep) {}
                return true;
            }
            _loginBusy = { at: Date.now(), text: msg.slice(0, 120) };
            try { _noteLoginFail(msg); } catch (eCount) {}
            try {
                window.localStorage
                    && window.localStorage.setItem(_LOGIN_BUSY_STORE, JSON.stringify(_loginBusy));
            } catch (e) {}
            // Spend the host seeder's five-attempt budget on the alert itself.
            // Its check is `attempts >= 5` at document start; leaving 0 there is
            // what let every reload press again and re-arm the server lockout.
            try {
                window.sessionStorage
                    && window.sessionStorage.setItem('dfGuestTries', '5');
                window.sessionStorage
                    && window.sessionStorage.setItem('dfGuestLastAt', String(Date.now()));
            } catch (e2) {}
            try { console.log('[AgentGuard] login cooldown armed by: ' + msg.slice(0, 120)); } catch (e2) {}
            return true;
        };
        try {
            let _origAlert = window.alert;
            window.alert = function(msg) {
                let busy = false;
                try { busy = _noteLoginBusy(msg); } catch (e) {}
                // A native alert blocks this page's JS thread: every directive times
                // out while it is on screen and only a person can dismiss it. The
                // text is already recorded in the cooldown, so the page stays
                // responsive (and the reason stays visible in the snapshot) instead
                // of wedging the automation behind a dialog.
                if (busy) {
                    try {
                        console.log('[AgentGuard] swallowed login alert: '
                                    + String(msg).slice(0, 120));
                    } catch (e2) {}
                    return;
                }
                if (typeof _origAlert === 'function') return _origAlert.call(window, msg);
            };
        } catch (e) {}
        // "The Dofus access has been revoked" is the game's own DOM popup
        // (`en[?ui.popup.accessDenied]`), not a JS alert, so the wrapper above never
        // sees it. An auto-started AI then keeps pressing login inside the lockout
        // and re-arms it, which is the "server busy keeps coming back" report. Scan
        // visible text (innerText ignores hidden templates) on a 5 s throttle and
        // route the same words through the same cooldown.
        let _lastPopupScan = 0;
        const _popupSig = function(text) {
            const m = String(text == null ? '' : text).match(
                /.{0,40}(?:access has been revoked|accessdenied|access revoked|permanently banned|server\s*busy).{0,40}/i);
            if (!m) return null;
            // Digits vary with timestamps and counts; the words are the identity.
            return m[0].replace(/\d+/g, '#').replace(/\s+/g, ' ').trim();
        };
        const _popupScan = function() {
            const now = Date.now();
            if (now - _lastPopupScan < 5000) return false;
            _lastPopupScan = now;
            try {
                const body = document.body;
                const txt = body && typeof body.innerText === 'string' ? body.innerText : '';
                let sig = _popupSig(txt);
                if (!sig) {
                    try {
                        window.localStorage
                            && window.localStorage.removeItem(_LOGIN_POPUP_STORE);
                    } catch (eGone) {}
                    return false;
                }
                let seen = null;
                try {
                    const rawSig = window.localStorage
                        && window.localStorage.getItem(_LOGIN_POPUP_STORE);
                    seen = rawSig ? JSON.parse(rawSig) : null;
                } catch (eSeen) { seen = null; }
                if (seen && seen.sig === sig
                        && now - Number(seen.at || 0) < _LOGIN_FAIL_WINDOW_MS) {
                    return false;
                }
                try {
                    window.localStorage && window.localStorage.setItem(
                        _LOGIN_POPUP_STORE, JSON.stringify({ sig: sig, at: now }));
                } catch (ePut) {}
                return _noteLoginBusy(sig);
            } catch (e) {}
            return false;
        };
        let _popupScanDebounce = null;
        const _schedPopupScan = function () {
            if (_popupScanDebounce) return;
            _popupScanDebounce = setTimeout(function () {
                _popupScanDebounce = null;
                try { _popupScan(); } catch (e) {}
            }, 250);
        };
        try {
            if (window.MutationObserver && document.documentElement) {
                const _popupObserver = new MutationObserver(_schedPopupScan);
                _popupObserver.observe(document.documentElement,
                                       { childList: true, subtree: true });
            }
        } catch (e) {}
        const _loginCooldown = function() {
            const nowMs = Date.now();
                        const kept = _pruneLoginFails(nowMs);
            let lastFail = 0;
            for (let i = 0; i < kept.length; i++) {
                const t = Number(kept[i]);
                if (t > lastFail) lastFail = t;
            }
            // The quiet is owned by the newest refusal and the number of refusals
            // behind it, not by the record that armed the first window: a reload
            // that dropped `_loginBusy` must not shorten an escalation.
            let until = 0, why = '';
            if (lastFail) {
                until = lastFail + _loginBackoff(_loginFails.length);
                why = 'quiet after ' + _loginFails.length + ' refused guest login(s)';
            }
            if (_loginBusy) {
                const busyUntil = Number(_loginBusy.until || 0)
                    || (Number(_loginBusy.at || 0)
                        + _loginBackoff(_loginFails.length || 1));
                if (busyUntil >= until && busyUntil > 0) {
                    until = busyUntil;
                    why = _loginBusy.text || why;
                }
            }
            if (!(until > nowMs)) {
                if (!_loginBusy) return null;
                // The lockout is over; give the host seeder its budget back so a
                // future launch seeds normally instead of inheriting the "5/5".
                _loginBusy = null;
                try { window.localStorage && window.localStorage.removeItem(_LOGIN_BUSY_STORE); } catch (e) {}
                try {
                    window.sessionStorage
                        && window.sessionStorage.setItem('dfGuestTries', '0');
                    window.sessionStorage
                        && window.sessionStorage.setItem('dfGuestLastAt', '0');
                } catch (e2) {}
                try { console.log('[AgentGuard] login cooldown expired; guest retry budget restored'); } catch (e3) {}
                return null;
            }
            return { at: lastFail || Number(_loginBusy.at || 0),
                     reason: why || 'login cooldown',
                     remaining_s: Math.ceil((until - nowMs) / 1000),
                     fails: _loginFails.length };
        };
        // The host seeder reloads the page when a login makes no progress in 60s.
        // At the login screen a reload is another login attempt, so inside the
        // cooldown it is refused: the lockout has to expire before the next press,
        // and a reload loop only keeps the server angry. `debug.reload` with
        // force:true sets `__agentReloadForced` to bypass this once.
        try {
            let _origReload = window.location && window.location.reload;
            if (typeof _origReload === 'function') {
                const _patchedReload = function() {
                    let forced = false;
                    try {
                        forced = !!window.__agentReloadForced;
                        window.__agentReloadForced = false;
                    } catch (eF) {}
                    if (!forced) {
                        let cool = null;
                        try { cool = _loginCooldown(); } catch (eC) {}
                        if (cool) {
                            try {
                                console.log('[AgentGuard] blocked reload with '
                                            + cool.remaining_s + 's of login cooldown left');
                            } catch (eL) {}
                            return undefined;
                        }
                    }
                    return _origReload.apply(window.location, arguments);
                };
                let _reloadPatched = false;
                try {
                    Object.defineProperty(window.location, 'reload', {
                        value: _patchedReload, configurable: true, writable: true
                    });
                    _reloadPatched = true;
                } catch (eDef) {}
                if (!_reloadPatched) {
                    try { window.location.reload = _patchedReload; _reloadPatched = true; } catch (eAsg) {}
                }
                try {
                    if (_reloadPatched) console.log('[AgentGuard] reload guarded against the login cooldown');
                } catch (eLog) {}
            }
        } catch (eR) {}
        // The host seeds a guest login itself (playWithGuest, a five-attempt budget,
        // and a reload when nothing moves in 60 s), so guarding only the agent's own
        // tool would leave three other callers pressing inside the cooldown. Wrap the
        // screen's methods once it exists: every caller then hits the same rule.
        // The host counts an attempt before it calls, so a refusal also resets its
        // counter -- five attempts spent while the server is busy would otherwise
        // leave the page with no attempt left once the cooldown expires.
        const _guardLoginScreen = function() {
            let ls = null;
            try { ls = window.gui && window.gui.loginScreen; } catch (e) { ls = null; }
            if (!ls || ls.__agentCooldownWrapped) return false;
            ls.__agentCooldownWrapped = true;
            const names = ['playWithGuest', '_createGuest', '_continueGuest',
                         '_continueGuestFollow'];
            // One initial press at a time. The host seeder presses 800ms after the
            // document and an auto-started AI loop presses on its own schedule; two
            // presses inside one server round trip are answered "Server busy" or
            // "already using that account" even with no lockout yet. `_continueGuestFollow`
            // is a follow-up step of a press that already happened, not a new one.
            const _singleFlight = { playWithGuest: true, _createGuest: true,
                                  _continueGuest: true };
            for (let i = 0; i < names.length; i++) {
                (function(name) {
                    const original = ls[name];
                    if (typeof original !== 'function') return;
                    ls[name] = function() {
                        const cool = _loginCooldown();
                        if (cool) {
                            try {
                                // Keep the host seeder's budget spent, not reset: a
                                // reset here is what re-armed the lockout every minute.
                                window.sessionStorage
                                    && window.sessionStorage.setItem('dfGuestTries', '5');
                                window.sessionStorage
                                    && window.sessionStorage.setItem('dfGuestLastAt',
                                                                   String(Date.now()));
                            } catch (e) {}
                            try {
                                console.log('[AgentGuard] refused loginScreen.' + name
                                            + '() with ' + cool.remaining_s
                                            + 's of login cooldown left');
                            } catch (e2) {}
                            return undefined;
                        }
                        const now = Date.now();
                        if (_singleFlight[name] && now - _lastLoginPress < 20000) {
                            try {
                                console.log('[AgentGuard] ignored loginScreen.' + name
                                            + '(): another login press was '
                                            + Math.round((now - _lastLoginPress) / 1000)
                                            + 's ago');
                            } catch (e3) {}
                            return undefined;
                        }
                        const callArgs = Array.prototype.slice.call(arguments);
                        // A press makes any popup on screen old news: if the server
                        // refuses again, the refusal must be able to arm a window.
                        try {
                            window.localStorage
                                && window.localStorage.removeItem(_LOGIN_POPUP_STORE);
                        } catch (eSigClear) {}
                        let out;
                        try {
                            out = original.apply(ls, callArgs);
                        } catch (eCall) {
                            // Measured on a fresh boot (build ad, 22:07): playWithGuest
                            // threw `Cannot read properties of null (reading 'error')`
                            // because the client's login manager was not initialised
                            // yet, and the host seeder presses only once per document.
                            // One delayed retry turns that into a login instead of a
                            // 60 s no-progress reload. A local throw is not a server
                            // refusal, so it does not count against the fail budget.
                            try {
                                console.log('[AgentGuard] loginScreen.' + name
                                            + ' threw; retrying once: ' + eCall);
                                setTimeout(function () {
                                    try {
                                        if (!_loginCooldown()) {
                                            if (_singleFlight[name]) {
                                                _lastLoginPress = Date.now();
                                            }
                                            original.apply(ls, callArgs);
                                        }
                                    } catch (eRetry) {}
                                }, 2500);
                            } catch (e4) {}
                            throw eCall;
                        }
                        if (_singleFlight[name]) _lastLoginPress = Date.now();
                        return out;
                    };
                })(names[i]);
            }
            try {
                const proto = Object.getPrototypeOf(ls);
                if (proto && typeof proto.hasAccount === 'function' && !proto.__agentHasAccountGuarded) {
                    proto.__agentHasAccountGuarded = true;
                    const _protoHasAccount = proto.hasAccount;
                    proto.hasAccount = function() {
                        try { return _protoHasAccount.apply(this, arguments); }
                        catch (eProtoHa) { return false; }
                    };
                }
            } catch (eProto) {}
            if (typeof ls.hasAccount === 'function' && !ls.__agentHasAccountGuarded) {
                ls.__agentHasAccountGuarded = true;
                const _origHasAccount = ls.hasAccount;
                ls.hasAccount = function() {
                    try { return _origHasAccount.apply(this, arguments); }
                    catch (eHa) { return false; }
                };
            }
            try { console.log('[AgentGuard] login screen wrapped for the login cooldown'); } catch (e) {}
            return true;
        };
        const _guardTimer = setInterval(function() {
            try { if (_guardLoginScreen()) clearInterval(_guardTimer); } catch (e) {}
        }, 150);
        // Shared 5s maintenance tick: re-guard screen on re-render and scan background popups.
        setInterval(function() {
            try { _guardLoginScreen(); } catch (e) {}
            try { _popupScan(); } catch (e2) {}
        }, 5000);

        // Guest *registration*, not just guest playback.
        //
        // playWithGuest() only replays a guest that is already stored. The bundle's
        // own body is:
        //     playWithGuest: function () {
        //         var e = this.getGuestAccount();
        //         return e.login && e.password ? this._login({account:e.login,password:e.password})
        //                                      : console.error(...);
        //     }
        // so on a profile with no stored guest `e` is null and the first property
        // read throws `TypeError: Cannot read properties of null (reading 'login')`.
        // That is exactly what a reset profile is, and what any slot with no pool
        // account is. Measured 2026-11-12 on dofus-02 after a reset:
        //     [Auth] No stored guest identity; client will register a fresh one
        //     [Auth] playWithGuest failed: TypeError ... (reading 'login')
        // and the window then sat on the login screen for the whole retry budget.
        //
        // The client's own registration is _createGuest(): it opens the
        // legal-agreement window and, when that window closes as *accepted*, runs
        //     requestWebAuthGuestToken -> requestWebAuthKey({guestToken})
        // which stores `guestAccount` and logs in. Nothing else in the bundle
        // creates a guest, and the window only needs one press -- so press it the
        // way the accept button does: `_canceled = false` then `close()`, which
        // runs the same close handler (setValue('guestAgreement', ...) + onValidate).
        // The visitor session belongs to this browser profile.
        const _agentGuestRegister = function() {
            let ls = null;
            try { ls = window.gui && window.gui.loginScreen; } catch (e) { ls = null; }
            if (!ls) return { ok: false, why: 'no login screen yet' };

            let stored = null;
            try { stored = typeof ls.getGuestAccount === 'function' ? ls.getGuestAccount() : null; }
            catch (eStored) { stored = null; }
            if (stored && stored.login && stored.password) {
                // A guest exists: this is playback, which is what the seeder
                // always meant to do.
                try { ls.playWithGuest(); return { ok: true, why: 'played the stored guest ' + stored.login }; }
                catch (ePlay) { return { ok: false, why: 'playWithGuest threw: ' + ePlay }; }
            }

            const accept = function() {
                let win = null;
                try {
                    const mgr = _agentWindowManager();
                    win = mgr && typeof mgr.getWindow === 'function' ? mgr.getWindow('legalAgreement') : null;
                } catch (eWin) { win = null; }
                if (!win || !win.openState) return false;
                try {
                    win._canceled = false;   // what the accept button sets before close()
                    win.close();             // runs the window's own close handler
                    console.log('[Auth] guest registration: accepted the legal-agreement'
                                + ' window for this profile');
                    return true;
                } catch (eClose) { return false; }
            };
            if (accept()) return { ok: true, why: 'accepted an already-open legal agreement' };

            try { ls._createGuest(); }
            catch (eCreate) { return { ok: false, why: '_createGuest threw: ' + eCreate }; }
            console.log('[Auth] no stored guest on this profile; registering a new one through the client');

            // The window opens on the next frame; press accept as soon as it is up.
            let tries = 0;
            const timer = setInterval(function() {
                tries++;
                if (accept() || tries > 40) clearInterval(timer);   // 40 x 250ms = 10s
            }, 250);
            return { ok: true, why: 'registering a fresh guest' };
        };
        try { window.__dfRegisterGuest = _agentGuestRegister; } catch (eReg) {}

        // Send a protocol message through the game's own connection manager.
        //
        // Every payload below was taken from a recorded session (see
        // docs/PROTOCOL_NOTES.md), never inferred from the bundle: a hand-built
        // message that the server disagrees with is a desync, and the client has
        // no way to recover from one.
        const _cmSend = function(name, args) {
            try {
                const cm = window.dofus && window.dofus.connectionManager;
                if (!cm) return { ok: false, error: 'connectionManager unavailable' };
                cm.sendMessage(name, args);
                // A directive is real activity; tell the client so it does not enter
                // inactive mode in the middle of a run.
                window.__agentMarkActivity('packet');
                return { ok: true };
            } catch (e) {
                return { ok: false, error: String(e) };
            }
        };

        // Claims that already ended a connection.
        //
        // A disconnect that follows a validation by a second is the server
        // answering the claim, and it is the most expensive label this agent can
        // collect. Remember the (quest, objective) pair the packet carried:
        // window.__agentRecordKick is called from the disconnect hook, and the
        // host seeds signatures extracted from old sessions before the page
        // loads. Nothing here is a quest list -- only what the server itself
        // rejected, on this machine or in a recorded session.
        const _KICK_STORE = 'dofus.agent.unsafeClaims.v1';
        // A signature is a hypothesis about one packet, and a wrong one permanently
        // disables an objective. Two costless corrections keep it honest: an accepted
        // validation clears its own signature (`__agentClearKick`), and a signature
        // older than a day is forgotten rather than trusted forever. A real kick is
        // re-learned with one disconnect; a stale false positive never expires
        // otherwise.
        const _KICK_TTL_MS = 24 * 60 * 60 * 1000;
        const _knownKickSignatures = function() {
            const out = {};
            const now = Date.now();
            try {
                const seeded = window.__agentKnownKickSignatures;
                if (seeded && seeded.length) {
                    for (let i = 0; i < seeded.length; i++) out[String(seeded[i])] = true;
                }
            } catch (e) {}
            try {
                const raw = window.localStorage && window.localStorage.getItem(_KICK_STORE);
                let saved = raw ? JSON.parse(raw) : null;
                if (saved && typeof saved === 'object') {
                    for (const k in saved) {
                        if (!Object.prototype.hasOwnProperty.call(saved, k)) continue;
                        let row = saved[k];
                        const at = row && typeof row === 'object' ? Number(row.at) : 0;
                        if (at && now - at > _KICK_TTL_MS) continue;
                        out[k] = true;
                    }
                }
            } catch (e) {}
            return out;
        };
        window.__agentClearKick = function(questId, objectiveId) {
            if (questId == null || objectiveId == null) return false;
            const sig = Number(questId) + '/' + Number(objectiveId);
            let cleared = false;
            // A seeded signature is a hypothesis too, and it is the only kind
            // with no expiry: without this, one wrong seed would disable the
            // objective in every future session, and the accepted validation
            // that proves it wrong had no effect at all on a fresh profile
            // (there is no localStorage row to delete).
            try {
                const seeded = window.__agentKnownKickSignatures;
                if (seeded && seeded.length) {
                    for (let i = seeded.length - 1; i >= 0; i--) {
                        if (String(seeded[i]) === sig) {
                            seeded.splice(i, 1);
                            cleared = true;
                        }
                    }
                }
            } catch (e) {}
            try {
                const raw = window.localStorage && window.localStorage.getItem(_KICK_STORE);
                let saved = raw ? JSON.parse(raw) : null;
                if (saved && typeof saved === 'object'
                        && Object.prototype.hasOwnProperty.call(saved, sig)) {
                    delete saved[sig];
                    if (window.localStorage) {
                        window.localStorage.setItem(_KICK_STORE, JSON.stringify(saved));
                    }
                    cleared = true;
                }
            } catch (e) {}
            if (cleared) {
                console.log('[AgentGuard] kick signature cleared by an accepted '
                            + 'validation: quest=' + questId + ' objective=' + objectiveId);
            }
            return cleared;
        };
        window.__agentRecordKick = function(via, reason, serverSide) {
            // A claim is blamed only for a close the *server* announced. The client
            // disconnects itself for INACTIVITY, SESSION_TIMED_OUT, CLIENT_CLOSING and
            // SWITCHING_TO_GAME, and a bare socket loss has no author; none of those
            // is the server answering a validation.
            if (serverSide !== true) return false;
            const why = String(reason == null ? '' : reason);
            if (/INACTIVITY|SESSION_TIMED_OUT|CLIENT_CLOSING|SWITCHING_TO_GAME|NICKNAME_CLOSING|ASSET_MISSING|UserClosing/i.test(why)) {
                return false;
            }
            const prev = window.__agentLastValidate;
            if (!prev || !prev.quest_id || !prev.objective_id) return false;
            const age = Date.now() - Number(prev.at || 0);
            if (age < 0 || age > 3000) return false;
            const sig = Number(prev.quest_id) + '/' + Number(prev.objective_id);
            let saved = {};
            try {
                const raw = window.localStorage && window.localStorage.getItem(_KICK_STORE);
                saved = raw ? JSON.parse(raw) : {};
                if (!saved || typeof saved !== 'object') saved = {};
            } catch (e) { saved = {}; }
            saved[sig] = { at: Date.now(), via: String(via || ''),
                           reason: why.slice(0, 80),
                           count: ((saved[sig] && saved[sig].count) || 0) + 1 };
            const keys = [];
            for (const k in saved) {
                if (Object.prototype.hasOwnProperty.call(saved, k)) keys.push(k);
            }
            while (keys.length > 500) delete saved[keys.shift()];
            try {
                if (window.localStorage) {
                    window.localStorage.setItem(_KICK_STORE, JSON.stringify(saved));
                }
            } catch (e) {}
            console.log('[AgentGuard] kick signature recorded: quest=' + prev.quest_id
                        + ' objective=' + prev.objective_id
                        + ' via=' + (via || '') + ' reason=' + why
                        + ' age_ms=' + age);
            return true;
        };

        // Whether a quest objective can be claimed safely.
        //
        // QuestObjectiveValidationMessage is a claim, and the server checks it
        // against its own quest state: a claim it did not expect ends the
        // connection (recorded as serverDisconnecting/SERVER_GONE within a
        // second of the packet). The client's quest model is only a copy of
        // that state and it lags -- it can still show the previous step, a
        // status from before a map change, or CAN_BE_FINISHED on an objective
        // whose event the server has not counted. So a claim is sent only when
        // the model says, at this instant, that this is the current objective,
        // that it is CAN_BE_FINISHED, that any counter it carries is complete,
        // that its type is one the client is allowed to report, that no earlier
        // claim of this pair ended the connection, and that nothing refreshed
        // the state or changed the map moments ago.
        const _questClaimCheck = function(qid, oid) {
            const now = Date.now();
            const sq = window.gui && window.gui.playerData && window.gui.playerData.quests
                && window.gui.playerData.quests.standardQuests;
            let q = null;
            try {
                if (sq && typeof sq.getActiveQuestById === 'function') {
                    q = sq.getActiveQuestById(qid) || sq.getActiveQuestById(String(qid));
                }
            } catch (e) {}
            if (!q || !q.objectives) {
                return { ok: false, reason: 'objective_not_in_client_model',
                         error: 'quest ' + qid + ' objective ' + oid
                             + ' is not in the client quest model; the client cannot see what it would claim' };
            }
            let target = null, current = null;
            for (let i = 0; i < q.objectives.length; i++) {
                const o = q.objectives[i] || {};
                if (o.objectiveStatus !== 0 && !current) current = o;
                if (Number(o.objectiveId) === oid) target = o;
            }
            if (!target) {
                return { ok: false, reason: 'objective_not_in_current_step',
                         error: 'objective ' + oid + ' is not part of quest ' + qid
                             + "'s current step" };
            }
            if (current && Number(current.objectiveId) !== oid) {
                return { ok: false, reason: 'objective_not_current',
                         current_objective_id: current.objectiveId,
                         error: 'objective ' + oid + ' is not the current objective (current is '
                             + current.objectiveId + ')' };
            }
            if (Number(target.objectiveStatus) !== 2) {
                return { ok: false, reason: 'objective_not_ready', status: target.objectiveStatus,
                         error: 'objective ' + oid + ' is not CAN_BE_FINISHED (status '
                             + target.objectiveStatus + ')' };
            }
            if (target.maxCompletion != null && target.curCompletion != null
                    && Number(target.curCompletion) < Number(target.maxCompletion)) {
                return { ok: false, reason: 'objective_count_incomplete',
                         cur_completion: target.curCompletion,
                         max_completion: target.maxCompletion,
                         error: 'objective ' + oid + ' is at ' + target.curCompletion + '/'
                             + target.maxCompletion + '; the server counts this one itself' };
            }
            // Types whose completion the server decides. Claiming one before
            // the server has counted the event is what the disconnect follows.
            let db = (q.dbObjectives && q.dbObjectives[oid]) || null;
            if (!db) {
                try {
                    const table = window.gui && window.gui.databases && window.gui.databases.QuestObjectives;
                    db = (table && table[oid]) || null;
                } catch (e) {}
            }
            let kind = (db && db._type) || target._type || null;
            const SERVER_TYPES = {
                // GoToNpc is the talk objective. The server counts the NPC
                // conversation, not a validation: measured 2026-10-24, claiming
                // tutorial objective 13922 (QuestObjectiveGoToNpc, "Talk to Ayin
                // Spyr") while the NPC was not on the map was followed 230 ms
                // later by serverDisconnecting SERVER_GONE.
                QuestObjectiveGoToNpc: true,
                // FreeForm is counted by the server too. Measured on dofus-05
                // (2026-10-28): claims of 3841/13537 at 23:59:22.352 and
                // 4260/14078 at 00:04:31.942 were each followed ~0.3 s later by
                // SERVER_GONE. CAN_BE_FINISHED only means the step is current;
                // the action the step names (talk, enter, use the gift) completes
                // it, and a refused claim ends the connection.
                QuestObjectiveFreeForm: true,
                QuestObjectiveDiscoverMap: true,
                QuestObjectiveDiscoverSubArea: true,
                QuestObjectiveFightMonster: true,
                QuestObjectiveFightMonstersOnMap: true,
                QuestObjectiveMultiFightMonster: true,
                QuestObjectiveWinMonsterInDungeon: true,
                QuestObjectiveWinMonsterInDungeonXTimes: true,
                QuestObjectiveWinMonsterInDungeonValidChallenge: true,
                QuestObjectiveWinPvpAgainstBreed: true,
                QuestObjectiveCraftXItem: true,
                QuestObjectiveBringItemToNpc: true,
                QuestObjectiveBringSoulToNpc: true,
                QuestObjectiveValidChallenge: true,
                QuestObjectiveDuelSpecificPlayer: true,
                QuestObjectivePoiId: true
            };
            let typeId = db && db.typeId != null ? Number(db.typeId)
                : (target.typeId != null ? Number(target.typeId) : null);
            // Fallback for builds where _type is absent: 1 is GoToNpc (measured on
            // objective 13922), 4 and 6 are the DiscoverMap and FightMonster ids in
            // this client's database, all types whose claims were followed by a
            // disconnect.
            if (!kind && (typeId === 1 || typeId === 4 || typeId === 6)) {
                kind = typeId === 1 ? 'QuestObjectiveGoToNpc'
                    : (typeId === 4 ? 'QuestObjectiveDiscoverMap' : 'QuestObjectiveFightMonster');
            }
            if (kind && SERVER_TYPES[kind]) {
                return { ok: false, reason: 'objective_server_counted', type: kind, type_id: typeId,
                         params: (db && db.parameters) || target.parameters || null,
                         error: 'objective ' + oid + ' (' + kind + ') is completed by the server; '
                             + 'perform the action instead of claiming it' };
            }
            // An unresolvable type is not permission to claim. Types absent from
            // SERVER_TYPES (FreeForm, Criterion) are still allowed below, but only
            // when the client model names them; an unnamed objective may be one the
            // server counts, and a wrong claim ends the connection.
            if (!kind) {
                return { ok: false, reason: 'objective_type_unknown', type_id: typeId,
                         params: (db && db.parameters) || target.parameters || null,
                         error: 'objective ' + oid + ' has no resolvable type in the client model; '
                             + 'perform the action instead of claiming it' };
            }
            try {
                if (_knownKickSignatures()[Number(qid) + '/' + Number(oid)]) {
                    return { ok: false, reason: 'known_kick_signature',
                             error: 'a previous claim of objective ' + oid + ' of quest ' + qid
                                 + ' ended the connection; perform the objective instead' };
                }
            } catch (e) {}
            const mapAt = Number(window.__agentLastMapChange || 0);
            if (mapAt && now - mapAt < 2000) {
                return { ok: false, reason: 'map_change_settling',
                         wait_ms: 2000 - (now - mapAt),
                         error: 'the map changed ' + (now - mapAt) + ' ms ago; the quest state is settling' };
            }
            const syncAt = Number(window.__agentLastQuestSync || 0);
            if (syncAt && now - syncAt < 800) {
                return { ok: false, reason: 'quest_state_syncing',
                         wait_ms: 800 - (now - syncAt),
                         error: 'the quest state was refreshed ' + (now - syncAt) + ' ms ago; retry in a moment' };
            }
            const prev = window.__agentLastValidate;
            if (prev && Number(prev.quest_id) === qid && Number(prev.objective_id) === oid
                    && now - prev.at < 5000) {
                return { ok: false, reason: 'validation_cooldown',
                         wait_ms: 5000 - (now - prev.at),
                         error: 'this objective was already claimed ' + (now - prev.at)
                             + ' ms ago; the server has not answered yet' };
            }
            return { ok: true };
        };

        // The interactive elements on the current map, as {elemId, skillInstanceUid}.
        // Harvest is `InteractiveUseRequestMessage` with exactly these two fields.
        //
        // The live client keeps them on the *renderer*:
        //   isoEngine.mapRenderer.interactiveElements[elemId] = {elementId, elementTypeId,
        //       enabledSkills, disabledSkills}
        //   isoEngine.mapRenderer.identifiedElements[elemId] = graphic with .position (cell)
        // Reading `isoEngine.interactiveElements` returned nothing on every map, so
        // tap.interactive reported "no visible interactive element" for every quest
        // objective that needs one (measured 2026-10-28 on map 145490432).
        const _interactives = function() {
            const out = [];
            const seen = {};
            const add = function(id, el, graphic) {
                const elemId = Number(id);
                if (!isFinite(elemId) || seen[elemId]) return;
                seen[elemId] = true;
                el = el || {};
                const g = graphic || {};
                const data = (g.data && typeof g.data === 'object') ? g.data : {};
                const enabled = [], disabled = [];
                try {
                    const en = el.enabledSkills || [];
                    for (let a = 0; a < en.length; a++) {
                        if (en[a] && en[a].skillInstanceUid != null) enabled.push(Number(en[a].skillInstanceUid));
                    }
                    const dis = el.disabledSkills || [];
                    for (let b = 0; b < dis.length; b++) {
                        if (dis[b] && dis[b].skillInstanceUid != null) disabled.push(Number(dis[b].skillInstanceUid));
                    }
                } catch (eSkills) {}
                let elName = el.name || (el.staticInfos && el.staticInfos.name)
                    || el._name || data.name || null;
                const cell = g.position != null ? g.position
                    : (data.position != null ? data.position
                    : (data.cellId != null ? data.cellId : null));
                out.push({
                    elemId: elemId,
                    skillInstanceUid: enabled.length ? enabled[0]
                        : (el.skillInstanceUid != null ? el.skillInstanceUid
                        : (disabled.length ? disabled[0] : null)),
                    enabled_skills: enabled,
                    disabled_skills: disabled,
                    element_type_id: el.elementTypeId != null ? Number(el.elementTypeId) : null,
                    is_door: !!el._isDoor,
                    cell: cell,
                    name: typeof elName === 'string' ? elName.slice(0, 60) : null
                });
            };
            try {
                const ie = window.isoEngine;
                const mr = ie && ie.mapRenderer;
                const lists = [
                    mr && mr.interactiveElements,
                    ie && ie.interactiveElements,
                    ie && ie.mapData && ie.mapData.interactiveElements
                ];
                for (let li = 0; li < lists.length; li++) {
                    const list = lists[li];
                    if (!list || typeof list !== 'object') continue;
                    for (const k in list) {
                        if (!Object.prototype.hasOwnProperty.call(list, k)) continue;
                        const el = list[k] || {};
                        const id = el.elementId != null ? el.elementId
                            : (el.id != null ? el.id
                            : (el.elemId != null ? el.elemId : parseInt(k, 10)));
                        const graphic = (mr && mr.identifiedElements ? mr.identifiedElements[id] : null) || null;
                        add(id, el, graphic);
                    }
                }
            } catch (e) {}
            return out;
        };

        // The fight's challenges, as the client received them. A challenge is
        // optional: the page only reports it so the planner and the outcome log
        // can see one existed, and so learning can add a small bonus for a
        // completed one without ever scoring a miss as a failure.
        //
        // The raw message carries ids, and its text fields were null on every
        // recorded fight; the names the client actually shows come from the
        // bundle's own panel (`gui.challengeIndicator.challengesData[id]`, filled
        // by setChallenge from `_name`/`_description`/`dropBonus`/`xpBonus`).
        // Merge that panel in, message first so a raw value still wins.
        const _challenges = function() {
            const out = [];
            try {
                const map = window.__agentChallenges || {};
                let panel = null;
                try {
                    panel = window.gui && window.gui.challengeIndicator;
                } catch (eP) {}
                const pdata = (panel && panel.challengesData) || null;
                for (const k in map) {
                    if (!Object.prototype.hasOwnProperty.call(map, k)) continue;
                    const row = map[k] || {};
                    if (row.id == null) continue;
                    const src = (pdata && pdata[row.id]) || {};
                    const pick = function(a, b) { return a != null ? a : b; };
                    const target = pick(row.target_id,
                        src.targetFighter && src.targetFighter.id != null
                            ? src.targetFighter.id : null);
                    const drop = pick(row.drop_bonus, src.dropBonus);
                    const xp = pick(row.xp_bonus, src.xpBonus);
                    const pts = pick(row.points, src.points);
                    out.push({
                        id: Number(row.id),
                        name: pick(row.name, src.name) || null,
                        description: pick(row.description, src.description) || null,
                        target_id: target != null ? Number(target) : null,
                        drop_bonus: drop != null ? Number(drop) : null,
                        xp_bonus: xp != null ? Number(xp) : null,
                        points: pts != null ? Number(pts) : null,
                        gfx_id: src.gfxId != null ? Number(src.gfxId) : null,
                        category_id: src.categoryId != null ? Number(src.categoryId) : null,
                        success: row.success === true ? true : (row.success === false ? false : null)
                    });
                }
            } catch (e) {}
            return out;
        };

        // The client's own fight-message stack, mapped to a compact battle log.
        // `fm.fightMessagesStack` is the bundle's per-fight message list; the page
        // already read the last 48 of it into `last_actions` but dropped the
        // fields that carry the actual numbers (`loss`, `permanentDamages`,
        // `shieldLoss`). This is the battle log the game itself keeps: who cast
        // what, on whom, for how much, AP/MP changes, deaths.
        // One fight message -> one battle-log row. Used by the reader below and by
        // the incoming-message tap, so both produce the same shape: who did what,
        // to whom, for how much, AP/MP changes, deaths.
        const _agentBattleRow = function(msg, type) {
            if (!msg || typeof msg !== 'object') return null;
            // fightMessagesStack entries are {msg, callback} wrappers on this
            // build (bundle: fightMessagesStack.push({msg: e, callback: t}));
            // reading _messageType off the wrapper yields nothing, which left
            // the harvest and the stack fallback permanently empty.
            if (msg.msg && typeof msg.msg === 'object'
                    && typeof msg.msg._messageType === 'string') msg = msg.msg;
            const mt = type || (typeof msg._messageType === 'string' ? msg._messageType : null);
            if (!mt) return null;
            return {
                type: mt,
                at_action: msg.actionId != null ? Number(msg.actionId) : null,
                source: msg.sourceId != null ? Number(msg.sourceId) : null,
                target: msg.targetId != null ? Number(msg.targetId) : null,
                spell: msg.spellId != null ? Number(msg.spellId) : null,
                spell_level: msg.spellLevel != null ? Number(msg.spellLevel) : null,
                cell: msg.cellId != null ? Number(msg.cellId) : null,
                destination_cell: msg.destinationCellId != null
                    ? Number(msg.destinationCellId) : null,
                effect: msg.effectId != null ? Number(msg.effectId) : null,
                critical: msg.critical != null ? Number(msg.critical) : null,
                delta: msg.delta != null ? Number(msg.delta) : null,
                value: msg.value != null ? Number(msg.value) : null,
                loss: msg.loss != null ? Number(msg.loss) : null,
                permanent_damages: msg.permanentDamages != null
                    ? Number(msg.permanentDamages) : null,
                shield_loss: msg.shieldLoss != null ? Number(msg.shieldLoss) : null,
                // 308/309 dodge rows (GameActionFightDodgePointLossMessage) and
                // ReduceDamagesMessage carry the figure in `amount`, not in
                // loss/value/delta; dropping it made a dodge indistinguishable
                // from a 0 AP/MP loss.
                amount: msg.amount != null ? Number(msg.amount) : null,
                key_movements: Array.isArray(msg.keyMovements)
                    ? msg.keyMovements.slice(0, 32) : null,
                fight_id: msg.fightId != null ? Number(msg.fightId) : null
            };
        };
        // Damaging actions arrive in messageSequence batches on this client, so the
        // emit tap alone saw only the standalone lifecycle messages (fight 900's
        // 22-row log had zero casts). The client keeps every fight message in
        // `fightMessagesStack`; copy the action-bearing rows out of it while the
        // fight runs, deduped by action id so a repoll cannot double-count.
        const _agentHarvestStack = function() {
            try {
                const fm = (window.gui && window.gui.fightManager) || window.fightManager;
                const stack = (fm && (fm.fightMessagesStack || fm._fightMessagesStack)) || null;
                if (!stack || typeof stack.length !== 'number' || !stack.length) return 0;
                const ring = window.__agentBattleRing || (window.__agentBattleRing = []);
                const sigs = window.__agentBattleSigs || (window.__agentBattleSigs = {});
                let added = 0;
                const start = Math.max(0, stack.length - 400);
                for (let i = start; i < stack.length; i++) {
                    const m = stack[i];
                    if (!m || typeof m !== 'object') continue;
                    const mm = (m.msg && typeof m.msg === 'object') ? m.msg : m;
                    const t = typeof mm._messageType === 'string' ? mm._messageType : null;
                    if (!t || t.indexOf('GameActionFight') !== 0) continue;
                    const row = _agentBattleRow(mm, t);
                    if (!row || row.at_action == null) continue;
                    const sig = [row.type, row.at_action, row.source, row.target,
                               row.spell, row.loss, row.value, row.delta, row.amount].join('|');
                    if (sigs[sig]) continue;
                    sigs[sig] = 1;
                    ring.push(row);
                    added++;
                }
                if (added) {
                    if (ring.length > 800) ring.splice(0, ring.length - 800);
                    const keys = Object.keys(sigs);
                    if (keys.length > 1200) {
                        window.__agentBattleSigs = {};
                        const keep = keys.slice(keys.length - 600);
                        for (let ki = 0; ki < keep.length; ki++) {
                            window.__agentBattleSigs[keep[ki]] = 1;
                        }
                    }
                }
                return added;
            } catch (e) { return 0; }
        };
        const _battleLog = function(limit) {
            const out = [];
            const cap = limit && limit > 0 ? Math.min(limit, 800) : 800;
            try {
                // Copy any action rows the tap missed (sequence batches) before
                // reading, so an end-of-fight read still sees the whole fight.
                try { _agentHarvestStack(); } catch (eH) {}
                // The tap first. The client's own stack is cleared when a fight ends
                // (measured on fights 124/125: `fightMessagesStack` was empty by the
                // time the end message arrived), which is exactly when the outcome row
                // needs the numbers, so a stack-only reader recorded `battle_log: []`
                // for both of them.
                const ring = window.__agentBattleRing || [];
                if (ring.length) {
                    const start = Math.max(0, ring.length - cap);
                    for (let r = start; r < ring.length; r++) {
                        if (ring[r]) out.push(ring[r]);
                    }
                    return out;
                }
                const fm = (window.gui && window.gui.fightManager) || window.fightManager;
                const stack = (fm && (fm.fightMessagesStack || fm._fightMessagesStack)) || [];
                const from = Math.max(0, stack.length - cap);
                for (let i = from; i < stack.length; i++) {
                    const row = _agentBattleRow(stack[i]);
                    if (row) out.push(row);
                }
            } catch (e) {}
            return out;
        };

        // Inventory lookup by name, so hdv.list / inv.sell can take a name like
        // every other verb instead of an internal uid.
        const _findItem = function(name) {
            const items = [];
            try {
                const inv = window.gui && window.gui.playerData && window.gui.playerData.inventory;
                let bag = (inv && (inv.items || inv.objects)) || null;
                if (bag && typeof bag === 'object') {
                    for (const k in bag) {
                        if (!Object.prototype.hasOwnProperty.call(bag, k)) continue;
                        const it = bag[k] || {};
                        items.push({ uid: it.objectUID != null ? it.objectUID : (it.uid != null ? it.uid : parseInt(k, 10)),
                                     gid: it.objectGID != null ? it.objectGID : (it.gid != null ? it.gid : null),
                                     quantity: it.quantity != null ? it.quantity : (it.count != null ? it.count : 1),
                                     name: it.name || it.itemName || '' });
                    }
                }
            } catch (e) {}
            if (!name) return items;
            const needle = String(name).toLowerCase();
            for (let i = 0; i < items.length; i++) {
                if (String(items[i].name).toLowerCase() === needle) return [items[i]];
            }
            for (let j = 0; j < items.length; j++) {
                if (String(items[j].name).toLowerCase().indexOf(needle) !== -1) return [items[j]];
            }
            return [];
        };

        // -- market price cache ------------------------------------------------
        //
        // Prices do not come back with the request that asks for them. A scan
        // sends ExchangeBidHouseTypeMessage / ExchangeBidHouseListMessage and the
        // numbers arrive later as ExchangeBidHouseInListAddedMessage; the server
        // also answers ObjectAveragePricesGetMessage with one table covering every
        // item on the server. Both land here, and nothing else does: this cache
        // only ever holds values the server actually sent, tagged with when and
        // from which message, so a listing can say where its price came from.
        const __PriceCache = {
            average: {},      // gid -> average price across the server
            listings: {},     // gid -> [{uid, price, quantity}] seen in a category
            averageAt: 0,
            listingAt: 0,
            averageRequestedAt: 0,
            // The game's own field names, taken from the bundle handlers:
            // ObjectAveragePricesMessage  {ids, avgPrices}
            // ExchangeBidHouseInList*Message {itemUID, objGenericId, prices, effects}
            // The earlier reader used prices/objectGID/objectUID and therefore
            // never cached a single server number.
            absorb: function(name, msg) {
                if (!msg || typeof msg !== 'object') return;
                if (name === 'ObjectAveragePricesMessage') {
                    const ids = msg.ids, prices = msg.avgPrices || msg.prices;
                    if (Object.prototype.toString.call(ids) !== '[object Array]') return;
                    if (Object.prototype.toString.call(prices) !== '[object Array]') return;
                    for (let i = 0; i < ids.length && i < prices.length; i++) {
                                                const gid = Number(ids[i]);
                        let price = Number(prices[i]);
                        if (gid > 0 && price > 0) this.average[gid] = price;
                    }
                    this.averageAt = Date.now();
                    return;
                }
                if (name === 'ExchangeBidHouseInListAddedMessage'
                        || name === 'ExchangeBidHouseInListUpdatedMessage') {
                    const g = Number(msg.objGenericId != null ? msg.objGenericId
                                 : msg.objectGID);
                    if (!(g > 0)) return;
                    const p = msg.prices;
                    if (Object.prototype.toString.call(p) !== '[object Array]') return;
                    const uid = msg.itemUID != null ? Number(msg.itemUID)
                            : (msg.objectUID != null ? Number(msg.objectUID) : null);
                    const rows = [];
                    for (let j = 0; j < p.length; j++) {
                        const price = Number(p[j]);
                        if (!(price > 0)) continue;
                        rows.push({ uid: uid, price: price, quantity: 1 });
                    }
                    if (rows.length) {
                        this.listings[g] = rows;
                        this.listingAt = Date.now();
                    }
                }
            },
            stats: function(gid) {
                const rows = this.listings[gid] || [];
                if (!rows.length) return null;
                const prices = rows.map(function(r) { return r.price; }).sort(function(a, b) { return a - b; });
                const mid = Math.floor(prices.length / 2);
                return {
                    count: prices.length,
                    min: prices[0],
                    median: prices.length % 2 ? prices[mid] : Math.round((prices[mid - 1] + prices[mid]) / 2),
                    max: prices[prices.length - 1],
                    source: 'listing',
                    age_ms: Date.now() - this.listingAt
                };
            },
            averageOf: function(gid) {
                const price = this.average[gid];
                if (!(price > 0)) return null;
                return { average: price, source: 'average', age_ms: Date.now() - this.averageAt };
            }
        };

        // The authoritative life state, read the same way the HUD reads it.
        // playerData carries lifePoints too, but in this build it stayed 0 while the
        // character stood in world at 55/55 (see the snapshot below), and a live
        // session refused every fight with "0 HP; revive before fighting".
        // isAlive() is the bundle's own test: state === STATUS_ALIVE_AND_KICKING.
        const _agentLife = function () {
            let pd = null;
            try { pd = (window.gui && window.gui.playerData) || null; } catch (e) {}
            let life = null, max = null, state = null, alive = null;
            try {
                const stats = pd && pd.characters && pd.characters.mainCharacter
                    && pd.characters.mainCharacter.characteristics;
                if (stats) {
                    if (stats.lifePoints != null) life = Number(stats.lifePoints);
                    if (stats.effectiveMaxLifePoints != null) {
                        max = Number(stats.effectiveMaxLifePoints);
                    } else if (stats.maxLifePoints != null) {
                        max = Number(stats.maxLifePoints);
                    }
                }
            } catch (e) {}
            try {
                if (pd && pd.state != null) state = Number(pd.state);
                if (pd && typeof pd.isAlive === 'function') alive = !!pd.isAlive();
            } catch (e) {}
            if (life == null && pd && pd.lifePoints != null) life = Number(pd.lifePoints);
            // A missing stat is not a death certificate: when nothing says the
            // character is dead, let the game reject the fight instead of blocking it.
            if (alive == null) alive = (life == null) ? true : life > 0;
            return { alive: alive, life: life, max: max, state: state };
        };
        const _agentSnapshot = function() {
            const snap = { connected: false, in_fight: false,
                source_snapshot: { epoch: window.__agentObservationEpoch,
                    sequence: ++_agentSnapshotSequence, at: Date.now(),
                    evidence_sequence: window.__agentEvidenceSequence },
                action_evidence: (window.__agentEvidenceLog || []).slice() };
            try {
                // The fields this used to read do not exist in this client build.
                // `playerData.character` is not an object with id/name/level (the
                // bundle never reads a field off it), `isoEngine.currentMapId` appears
                // zero times, and `playerData.characteristics` likewise — so every
                // value came back null while the character stood on Astrub 4,-21.
                // A reader that returns nulls is indistinguishable from a character
                // that is not in the game, and the agent correctly refused to act on
                // an empty world. The real shape, taken from the bundle itself:
                //   playerData.characterBaseInformations  {id,name,level,breed,sex}
                //   playerData.position                   {mapId,coordinates{posX,posY},...}
                //   playerData.isFighting                 bool
                //   isoEngine.actorManager.userActor      the player's own actor
                const first = function (fns) {
                    for (let i = 0; i < fns.length; i++) {
                        try { const v = fns[i](); if (v !== undefined && v !== null) return v; }
                        catch (e) {}
                    }
                    return null;
                };
                const pd = (window.gui && window.gui.playerData) || null;
                const base = (pd && pd.characterBaseInformations) || {};
                const pos = (pd && pd.position) || {};
                const coords = pos.coordinates || {};
                let ua = null;
                try { ua = window.isoEngine && window.isoEngine.actorManager
                    && window.isoEngine.actorManager.userActor; } catch (e) {}
                // The bundle keeps `window.gui.isConnected` as the session flag: it
                // is set on connect and cleared on disconnect. `dofus.connectionManager`
                // outlives the socket, so its flag went stale and reported a banned,
                // logged-out client as connected. Accept only a strict boolean true;
                // a truthy string or number is not a live session.
                let guiConnected = false;
                try {
                    guiConnected = !!(window.gui && window.gui.isConnected === true);
                } catch (eGuiConnected) { guiConnected = false; }
                snap.connected = guiConnected;
                snap.character = {
                    id: first([function(){ return base.id; }, function(){ return pd.id; }]),
                    name: base.name || null,
                    level: first([function(){ return base.level; }]),
                    breed: first([function(){ return base.breed && base.breed.name; },
                                  function(){ return base.breed; }])
                };
                const mapId = first([
                    function(){ return pos.mapId; },
                    function(){ return window.isoEngine.mapData.mapId; }
                ]);
                snap.position = {
                    cell: first([
                        function(){ return ua.position.cell; },
                        function(){ return ua.cellId; },
                        function(){ return pos.cell; }
                    ]),
                    x: first([function(){ return coords.posX; }, function(){ return pos.x; }]),
                    y: first([function(){ return coords.posY; }, function(){ return pos.y; }]),
                    map_id: mapId
                };
                // Connected is not the same as in-world. The client stays connected at
                // character selection, where every action silently does nothing — and
                // position.mapId is 0 there. A stale map id must not resurrect a
                // dropped session, so in_world is gated by the session flag itself.
                snap.in_world = snap.connected && mapId != null && Number(mapId) > 0;
                try {
                    if (snap.in_world) {
                        _clearLoginFails();
                        _clearLoginBan();
                    }
                } catch (eClear) {}
                // Whether the login screen is refusing this account for good. The
                // autopilot stops the loop on this instead of pressing login into
                // a permanent refusal; a cooldown would only delay the same answer.
                try { snap.login = _agentLoginBan(); } catch (eBan) {}
                let stats = (ua && ua.stats) || {};
                // The live stats live on the selected character, not on playerData:
                //   playerData.characters.mainCharacter.characteristics
                // That is what the bundle's own HUD and XP gauge read. playerData has
                // lifePoints/actionPoints keys too, but they stayed at 0 while the
                // character stood in world, and `first()` treats 0 as a real value,
                // so the actor fallback was never reached. Read the character stats
                // first and keep the others as fallbacks.
                let chars = null;
                try {
                    chars = (pd && pd.characters && pd.characters.mainCharacter
                        && pd.characters.mainCharacter.characteristics) || null;
                } catch (e) {}
                try {
                    const charStats = _agentExtractStats(chars);
                    const primaryElem = _agentPrimaryElement(charStats, pd);
                    snap.character.stats = charStats;
                    snap.character.element = primaryElem;
                    snap.stats = charStats;
                    snap.element = primaryElem;
                } catch (eStats) {
                    snap.character.stats = { strength: 0, intelligence: 0, chance: 0, agility: 0, vitality: 0, wisdom: 0 };
                    snap.character.element = 'earth';
                    snap.stats = snap.character.stats;
                    snap.element = 'earth';
                }
                snap.hp = {
                    life: first([function(){ return chars && chars.lifePoints; },
                                 function(){ return pd.lifePoints; },
                                 function(){ return stats.lifePoints; },
                                 function(){ return base.lifePoints; }]),
                    max: first([function(){ return chars && chars.effectiveMaxLifePoints; },
                                function(){ return chars && chars.maxLifePoints; },
                                function(){ return pd.effectiveMaxLifePoints; },
                                function(){ return stats.maxLifePoints; },
                                function(){ return base.maxLifePoints; }]),
                    ap: first([function(){ return chars && chars.actionPointsCurrent; },
                               function(){ return pd.actionPoints; },
                               function(){ return stats.actionPoints; }]),
                    mp: first([function(){ return chars && chars.movementPointsCurrent; },
                               function(){ return pd.movementPoints; },
                               function(){ return stats.movementPoints; }])
                };
                const lifeSelf = _agentLife();
                snap.alive = lifeSelf.alive;
                snap.life_state = lifeSelf.state;
                // Unspent points are part of the character's state: a level-up that
                // nobody spends leaves every later fight at base stats, which looks
                // like a balance problem rather than the housekeeping gap it is.
                try {
                    const hm = pd.characters && pd.characters.mainCharacter;
                    const hc = hm && hm.characteristics;
                    snap.points = {
                        stats: _agentNum(hc && hc.statsPoints),
                        spells: _agentNum(hc && hc.spellsPoints)
                    };
                } catch (e) { snap.points = null; }
                snap.in_fight = !!(pd && pd.isFighting);
                // The server's verdict on the previous fight, and the id of the
                // one in progress: an outcome inferred from HP cannot tell a win
                // from a flee, and the id is what ties a join to that verdict.
                snap.last_fight_end = window.__agentLastFightEnd || null;
                try {
                    const fmSnap = (window.gui && window.gui.fightManager)
                        || window.fightManager || null;
                    snap.fight_id = fmSnap && fmSnap.fightId != null
                        ? Number(fmSnap.fightId) : null;
                } catch (eFightId) { snap.fight_id = null; }
                // Optional fight challenges and the tail of the client's own
                // battle log. Both are reads: nothing here changes play.
                snap.challenges = _challenges();
                try { snap.battle_log_tail = _battleLog(12); } catch (eBt) { snap.battle_log_tail = []; }
                // A talk objective opens a dialog; without this flag the verifier sees
                // no change and calls the step a noop, and the loop retires a quest
                // that was actually progressing.
                snap.in_dialog = !!(pd && pd.isInDialog);
                // The dialog itself: the question and every reply, with the
                // server reply id aligned to each string. `in_dialog` alone told
                // the policy that a choice existed but not what the choices were,
                // so it could only pick index 0 and hope.
                try {
                    snap.dialog = _agentDialogState();
                } catch (e) { snap.dialog = null; }
                // Structured UI state for the brain: open windows/popups
                // (`snap.ui_open`, `snap.top_window`), the open dialog
                // (`snap.dialog_question`, `snap.dialog_options`) and the
                // overlay type (`snap.overlay`). These ride the snapshot the
                // host already reads -- `__agentDirectiveWithSnapshot` calls
                // `__agentSnapshot()` on every action -- so adding them here is
                // zero extra wire traffic. All reads are live object reads.
                try {
                    const uiState = _agentUIState();
                    snap.ui_open = uiState.windows.length > 0
                        || uiState.dialog.open || uiState.overlay.visible;
                    snap.top_window = null;
                    for (let i = 0; i < uiState.windows.length; i++) {
                        if (uiState.windows[i].focused) {
                            snap.top_window = uiState.windows[i].type;
                            break;
                        }
                    }
                    snap.dialog_question = uiState.dialog.question;
                    snap.dialog_options = uiState.dialog.options.map(function (o) {
                        return o.replyId;
                    });
                    snap.overlay = uiState.overlay.visible ? uiState.overlay.type : null;
                    // The structured window list itself (type/title/buttons/
                    // inputs/focused): ui_open/top_window alone cannot tell a
                    // policy which buttons a window offers or what its fields
                    // hold. Bounded by _agentUIWindows (24 windows).
                    snap.windows = uiState.windows;
                    snap.controls = uiState.controls;
                } catch (eUI) {
                    snap.ui_open = false;
                    snap.top_window = null;
                    snap.dialog_question = null;
                    snap.dialog_options = [];
                    snap.overlay = null;
                    snap.windows = [];
                    snap.controls = [];
                }
                // Why the previous connection ended, if it did. Carried in the
                // observation so a session that died of a kick can be told apart from one
                // that was closed by hand — the two look identical from the host side.
                snap.agent_build = window.__agentBuild || null;
                try { snap.login_cooldown = _loginCooldown(); } catch (e) { snap.login_cooldown = null; }
                // Last refusal seen at the auth HTTP seam (status + reason + host,
                // never credentials). Lets a caller tell a BAN from a cooldown and
                // from an incompatible build without reading the DOM.
                snap.auth = window.__dfLastAuth || null;
                snap.last_disconnect = window.__agentLastDisconnect || null;
                // What the last navigation attempt actually did. A failed walk and a
                // rejected transition look identical in the position fields; this
                // says which one happened, and at which cell.
                snap.last_nav = window.__agentLastNav || null;
                snap.last_talk = window.__agentLastTalk || null;
                snap.last_fight_action = window.__agentLastFight || null;
                // Liveness witness. A prevented AFK drop is silent, so "the run was
                // not kicked" proves nothing on its own; this says the client's own
                // activity flag was really flipped, how often, what flipped it last,
                // and how stale that flip is. `present:false` is the case a keep-alive
                // must never pretend to cover: the client has no recordActivity to call.
                try {
                    const ka = window.__agentActivity;
                    const tr = window.__agentActivityTracker
                        ? window.__agentActivityTracker() : null;
                    const trTarget = tr && tr.target;
                    snap.keep_alive = ka ? {
                        marks: ka.marks || 0, failed: ka.failed || 0,
                        present: !!ka.present, via: ka.via || null,
                        last_source: ka.last_source || null,
                        idle_ms: ka.last_ts ? (Date.now() - ka.last_ts) : null,
                        // The client's own side of the same clock: what it currently
                        // believes about this session. `age_ms` is how far its
                        // countdown has run (it warns at 300000 and drops at 600000),
                        // and `inactive` is the flag that, once set, means the next
                        // check disconnects. Read, never written by us directly.
                        age_ms: trTarget && trTarget.lastActivityTime
                            ? (Date.now() - trTarget.lastActivityTime) : null,
                        inactive: trTarget ? !!trTarget.isInactive : null
                    } : null;
                } catch (e) { snap.keep_alive = null; }
                // What the page was laid out for versus what it has now. A pre-world
                // client keeps the geometry it booted with, so a drifted pair is the
                // signature of the squashed login screen the operator sees as "this
                // instance is broken".
                try {
                    if (typeof window.__agentGeometryRecover === 'function') {
                        window.__agentGeometryRecover('observation');
                    }
                    snap.geometry = (typeof window.__agentGeometry === 'function')
                        ? window.__agentGeometry() : null;
                } catch (e) { snap.geometry = null; }
                // Trusted input seen by the page. `during_run` is the count of human
                // input events that arrived while the loop was running -- the manual
                // intervention the goal is measured against. Agent clicks are
                // synthesised and never land here.
                try {
                    snap.user_input = (typeof window.__agentUserInput === 'function')
                        ? window.__agentUserInput() : null;
                } catch (e) { snap.user_input = null; }
                // The map's exits, NPCs and interactive elements: the details a
                // policy needs to choose a specific spot, not just a map id.
                try {
                    if (typeof _agentMapDetails === 'function') {
                        snap.map = _agentMapDetails();
                    }
                } catch (e) { snap.map = null; }
                // The tutorial's own gate: which crossings it allows, which cells it
                // lets the character stand on, and which NPC it lets it tap. During
                // the tutorial the client refuses actions outside that set, so the
                // planner needs it to pick a step it can actually complete.
                try {
                    snap.tutorial = _agentTutorial();
                } catch (e) { snap.tutorial = null; }
                // The client's own refusal channel. Everything the server
                // answers in words -- a talk that opens nothing, an item the
                // client will not place, an objective it will not validate --
                // arrives as TextInformationMessage and is routed by the
                // bundle's handler to gui.chat.logError (msgType ERROR) or
                // gui.chat.logMsg. The page kept none of it, so a refused
                // action and a silent one were indistinguishable in every log.
                try { _agentHookClientErrors(window.gui && window.gui.chat); }
                catch (eHook) {}
                if (_agentClientErrors.length) {
                    snap.client_errors = _agentClientErrors.slice(-5);
                }
                // Inbound chat, last 20 of the bounded (200) ring tapped at the
                // same gui.chat seam as the client-errors hook above.
                try { _agentHookChat(window.gui && window.gui.chat); }
                catch (eHookChat) {}
                snap.chat = (window.__agentChatRing || []).slice(-20);
                snap.chat_truncated = (window.__agentChatRing || []).length > 20
                    || (window.__agentChatDropped || 0) > 0;

                // Quest state. Without it the planner is blind: it cannot tell which
                // quests are open, which objective is current, or which one is ready to
                // hand in. It was planning against an observation that carried none of
                // this, so every step re-accepted a quest and nothing could progress.
                //
                // The client's own model (from the bundle): an active quest has
                // `objectives[{objectiveId, objectiveStatus}]` and a live `stepId`, and
                // objectiveStatus is {FINISHED:0, ACTIVE:1, CAN_BE_FINISHED:2}. It does NOT
                // carry `finishedCount`: the bundle assigns that only while building the
                // finished-quests map, so on an active quest it is undefined (see
                // `_questProgress`). Status 2 is the interesting one: the conditions are met
                // and the objective only needs QuestObjectiveValidationMessage to be claimed.
                // An objective's type and parameters live in the quest's own
                // `dbObjectives` table, which the client loads from the game database
                // and which is newer than any knowledge-base snapshot. Without them the
                // planner saw an id and a status and could do nothing but re-send the
                // validation message: the tutorial quest it was stuck on (3841) is not
                // in quests_full.json at all, so there was no type to translate.
                const _objParams = function (raw) {
                    const out = {};
                    if (!raw) return out;
                    if (raw.length !== undefined && typeof raw !== 'string') {
                        if (raw.length > 0 && raw[0] != null) out.parameter0 = raw[0];
                        if (raw.length > 1 && raw[1] != null) out.parameter1 = raw[1];
                    } else if (typeof raw === 'object') {
                        for (const k in raw) {
                            if (raw.hasOwnProperty(k) && raw[k] != null) out[k] = raw[k];
                        }
                    }
                    return out;
                };
                // The quest's own dbObjectives is filled asynchronously from the
                // client's game database. A quest can therefore be active while that
                // table is still empty for it, which is what left some objectives as
                // bare ids. The same table is available globally once the client has
                // loaded its databases, so use it as a generic fallback -- the raw id
                // lookup is not specific to any quest.
                const _rawObjectiveDb = function (id) {
                    try {
                        const dbs = window.gui && window.gui.databases;
                        const table = dbs && dbs.QuestObjectives;
                        return (table && table[id]) || null;
                    } catch (e) { return null; }
                };
                // `typeId` is the objective type the planner translates; the bundle
                // itself formats text from `_type`. They are the same enum, so prefer
                // typeId and fall back rather than emit a null type on a build that
                // only carries one of them.
                const _objMeta = function (o, db, raw) {
                    const d = db || {};
                    const r = raw || {};
                    const meta = {};
                    const t = d.typeId != null ? d.typeId
                        : (o.typeId != null ? o.typeId
                        : (d._type != null ? d._type
                        : (r.typeId != null ? r.typeId : r._type)));
                    if (t != null && !isNaN(Number(t))) meta.type_id = Number(t);
                    // `_type` is the game's own class name for the objective
                    // (QuestObjectiveDiscoverMap, QuestObjectiveFightMonster,
                    // ...). It decides who completes the objective: the client
                    // reports some, the server counts the rest, and a claim on
                    // a server-counted one before its event is a disconnect.
                    let tn = d._type || o._type || r._type;
                    if (typeof tn === 'string' && tn) meta.type = tn;
                    if (o.curCompletion != null && !isNaN(Number(o.curCompletion))) {
                        meta.cur_completion = Number(o.curCompletion);
                    }
                    if (o.maxCompletion != null && !isNaN(Number(o.maxCompletion))) {
                        meta.max_completion = Number(o.maxCompletion);
                    }
                    const m = Number(d.mapId || r.mapId || 0);
                    if (m) meta.map_id = m;
                    const p = _objParams(d.parameters || r.parameters);
                    const keys = [];
                    for (const pk in p) if (p.hasOwnProperty(pk)) keys.push(pk);
                    if (keys.length) meta.params = p;
                    if (typeof o.text === 'string') meta.text = o.text;
                    else if (typeof d.text === 'string') meta.text = d.text;
                    else if (typeof r.text === 'string') meta.text = r.text;
                    const sid = d.stepId != null ? d.stepId : r.stepId;
                    if (sid != null) meta.step_id = Number(sid);
                    return meta;
                };
                const _objEntry = function (base, meta) {
                    for (const k in meta) if (meta.hasOwnProperty(k)) base[k] = meta[k];
                    return base;
                };
                // Where the character actually is in a quest. `finishedCount` cannot answer
                // this: the bundle writes it only in the QuestValidatedMessage handler, after
                // `removeActiveQuestById` and with the value 1, i.e. on the quest it is moving
                // into the finished list. On an active quest the property is undefined, so a
                // progress signal built on it reads 0 forever (14,899 live rows said so).
                // The client's own criterion code measures the same thing as the position of
                // the live `stepId` in `dbQuest.stepIds`, which the step handlers do update.
                const _questProgress = function (q) {
                    const out = {index: 0, step_id: 0};
                    try {
                        const sid = q && q.stepId;
                        if (sid != null && !isNaN(Number(sid))) out.step_id = Number(sid);
                        const sids = q && q.dbQuest && q.dbQuest.stepIds;
                        if (Array.isArray(sids) && sids.length && out.step_id) {
                            const at = sids.indexOf(out.step_id);
                            if (at > 0) out.index = at;
                        }
                    } catch (e) {}
                    return out;
                };
                // G29: the downloaded quest cache is another game's (its ids stop at
                // 2,546; live ids start at 3,841), so nothing in it describes the quests
                // this character holds. The client does: every active quest carries its
                // own dbQuest (stepIds, nameId), dbSteps (objectiveIds, nameId,
                // descriptionId) and dbObjectives (typeId/_type, parameters, mapId,
                // stepId, text). Publish that graph as a bounded read so the knowledge
                // layer can use observed rows instead of the foreign cache. Nothing here
                // sends; an empty catalog is a fact about this build, not an error.
                const _agentQuestCatalog = function (q, qid, prog, budget) {
                    const MAX_STEPS = 40, MAX_OBJECTIVES = 40, MAX_UNLISTED = 20;
                    // A per-quest cap alone lets 12 quests put 19,200 objectives in one
                    // snapshot. The caller passes one budget shared by every active quest,
                    // so the whole catalogue stays small enough to log and send per step.
                    if (!budget) {
                        budget = {steps: MAX_STEPS, objectives: MAX_OBJECTIVES,
                                  truncated: false};
                    }
                    const out = { id: Number(qid), steps: [], truncated: false };
                    try {
                        const dq = q.dbQuest || {};
                        if (dq.nameId != null) out.name = dq.nameId;
                        const sids = Array.isArray(dq.stepIds) ? dq.stepIds : [];
                        const stepCap = Math.min(MAX_STEPS,
                            Math.max(0, Math.floor(budget.steps)));
                        const shownSteps = Math.min(sids.length, stepCap);
                        if (sids.length > shownSteps) {
                            out.truncated = true;
                            budget.truncated = true;
                        }
                        out.step_ids = sids.slice(0, shownSteps).map(Number);
                        if (prog) {
                            out.step_index = prog.index;
                            out.step_id = prog.step_id;
                        }
                        const dsteps = q.dbSteps || {};
                        const dbs = q.dbObjectives || {};
                        const seen = {};
                        for (let si = 0; si < shownSteps; si++) {
                            budget.steps -= 1;
                            const sid = Number(sids[si]);
                            const ds = dsteps[sids[si]] || {};
                            const oids = Array.isArray(ds.objectiveIds) ? ds.objectiveIds : [];
                            const step = { id: sid, objectives: [] };
                            if (ds.nameId != null) step.name = ds.nameId;
                            if (ds.descriptionId != null) step.description = ds.descriptionId;
                            const objCap = Math.min(MAX_OBJECTIVES,
                                Math.max(0, Math.floor(budget.objectives)));
                            for (let oi = 0; oi < oids.length && step.objectives.length < objCap; oi++) {
                                const oid = Number(oids[oi]);
                                if (isNaN(oid) || seen[oid]) continue;
                                seen[oid] = true;
                                budget.objectives -= 1;
                                step.objectives.push(_objEntry({ id: oid },
                                    _objMeta({ objectiveId: oid },
                                             dbs[oids[oi]] || dbs[oid] || null,
                                             _rawObjectiveDb(oid))));
                            }
                            if (step.objectives.length < oids.length) {
                                out.truncated = true;
                                budget.truncated = true;
                            }
                            out.steps.push(step);
                        }
                        // The objective table is filled asynchronously and can hold rows
                        // the step graph does not list yet; keep them, or the capture
                        // loses exactly the rows it was built to observe.
                        const rest = [];
                        const restCap = Math.min(MAX_UNLISTED,
                            Math.max(0, Math.floor(budget.objectives)));
                        for (const key in dbs) {
                            if (rest.length >= restCap) break;
                            if (!Object.prototype.hasOwnProperty.call(dbs, key)) continue;
                            const kid = Number(key);
                            if (isNaN(kid) || seen[kid]) continue;
                            seen[kid] = true;
                            budget.objectives -= 1;
                            rest.push(_objEntry({ id: kid },
                                _objMeta({ objectiveId: kid }, dbs[key],
                                         _rawObjectiveDb(kid))));
                        }
                        if (rest.length) {
                            out.steps.push({ id: null, unlisted: true,
                                              objectives: rest });
                            if (rest.length >= restCap) {
                                out.truncated = true;
                                budget.truncated = true;
                            }
                        }
                    } catch (e) { out.error = String(e); }
                    return out;
                };
                const qs = { active: {}, steps: {}, current: null, ready: [],
                    step_objectives: [], completed: 0, finished: 0, catalog: [],
                    catalog_status: {quests: 0, steps: 0, objectives: 0, truncated: false} };
                try {
                    const sq = pd && pd.quests && pd.quests.standardQuests;
                    if (sq && typeof sq.getListOfActiveQuestsId === 'function') {
                        const qids = sq.getListOfActiveQuestsId() || [];
                        const perQuest = {};
                        // One budget for the whole catalogue: 12 quests x 40 steps x 40
                        // objectives would otherwise be 19,200 rows in every snapshot.
                        const catalogBudget = {steps: 60, objectives: 80,
                                             truncated: false};
                        for (let qi = 0; qi < qids.length; qi++) {
                            const qid = qids[qi];
                            const q = sq.getActiveQuestById(qid);
                            if (!q) continue;
                            const prog = _questProgress(q);
                            qs.active[qid] = prog.index;
                            qs.steps[qid] = prog.step_id;
                            qs.completed += prog.index;
                            const objs = q.objectives || [];
                            const dbs = q.dbObjectives || {};
                            perQuest[qid] = [];
                            for (let oi = 0; oi < objs.length; oi++) {
                                const o = objs[oi] || {};
                                let st = o.objectiveStatus;
                                const meta = _objMeta(o, dbs[o.objectiveId],
                                                    _rawObjectiveDb(o.objectiveId));
                                perQuest[qid].push(_objEntry(
                                    { id: o.objectiveId, done: st === 0, status: st }, meta));
                                if (st === 2) qs.ready.push(_objEntry(
                                    { quest_id: qid, objective_id: o.objectiveId }, meta));
                                if (st !== 0 && !qs.current) {
                                    qs.current = _objEntry(
                                        { quest_id: qid, step: prog.index,
                                          objective_id: o.objectiveId, status: st }, meta);
                                }
                            }
                            // G29 capture, bounded: the graph of the quests this
                            // character actually holds, read from the client's own
                            // tables, sharing one budget across quests.
                            if (qs.catalog.length < 12) {
                                if (catalogBudget.steps <= 0
                                        && catalogBudget.objectives <= 0) {
                                    qs.catalog_status.truncated = true;
                                } else {
                                    const cat = _agentQuestCatalog(q, qid, prog,
                                                                 catalogBudget);
                                    qs.catalog.push(cat);
                                    qs.catalog_status.quests += 1;
                                    for (let ci = 0; ci < cat.steps.length; ci++) {
                                        qs.catalog_status.steps += 1;
                                        qs.catalog_status.objectives +=
                                            (cat.steps[ci].objectives || []).length;
                                    }
                                    if (cat.truncated || catalogBudget.truncated) {
                                        qs.catalog_status.truncated = true;
                                    }
                                }
                            }
                        }
                        if (qs.current) qs.step_objectives = perQuest[qs.current.quest_id] || [];
                        // Quests the character has actually finished. This is the one
                        // progress quantity in the goal that only goes up, and the client
                        // publishes it as a list of ids.
                        if (typeof sq.getListOfFinishedQuestsId === 'function') {
                            const fq = sq.getListOfFinishedQuestsId() || [];
                            qs.finished = fq.length;
                        }
                    }
                } catch (e) {}
                snap.quests_active = qs.active;
                snap.quest_steps = qs.steps;
                snap.quests_finished = qs.finished;
                snap.current_objective = qs.current;
                snap.ready_objectives = qs.ready;
                snap.step_objectives = qs.step_objectives;
                qs.completed = Math.max(0, Number(qs.completed) || 0);
                snap.objectives_completed = qs.completed;
                // The client's own quest graph (G29 capture). `quest_catalog_status` is
                // the census a live run reads first: quests > 0 with objectives > 0 is
                // the proof the tables are populated, and 0 says the capture found
                // nothing rather than silently reading an empty table.
                snap.quests_catalog = qs.catalog;
                snap.quest_catalog_status = qs.catalog_status;
                // Which windows the player has open. The tutorial's UI steps are
                // presses on the client's menu, so the planner needs to see a
                // window stay open (the step completes on the press, not on a
                // claim) and close it again before walking on.
                snap.open_windows = _agentOpenWindows();
                snap.menu_icons = _agentMenuIcons();
                // XP is what makes a farm measurable: it is the only quantity the
                // client reports on every kill, and a fight that yields 0 xp is a
                // fight that was lost or abandoned. Read several candidate keys
                // because the field name differs across client builds.
                // `ch` used to be playerData.character, which does not exist. Leaving
                // the reference in place after switching to characterBaseInformations
                // threw here — and because the whole body is wrapped in one try/catch,
                // every field below it (kamas, inventory) silently vanished and the
                // snapshot came back with an `error` key instead.
                snap.xp = first([function(){ return chars && chars.experience; },
                                 function(){ return base.experience; },
                                 function(){ return pd.experience; },
                                 function(){ return base.xp; }]);
                snap.xp_level = first([function(){ return base.experienceLevel; },
                                       function(){ return base.level; }]);
                snap.kamas = (pd && pd.inventory && pd.inventory.kamas != null)
                    ? pd.inventory.kamas : null;
                if (window.__FarmBot) {
                    snap.auto_fight = !!window.__FarmBot.enabled;
                    snap.farm_state = window.__FarmBot.state || null;
                    // Running counters ride along with every observation, so a
                    // session's progress is reconstructible from the log alone.
                    try {
                        snap.farm_session = (window.__FarmBot.sessionSummary
                            ? window.__FarmBot.sessionSummary() : null);
                    } catch(e) { snap.farm_session = null; }
                }
                // Inventory probe. Item GIDs are returned raw; the Python agent maps
                // gid -> name from its local items cache (no per-item DOM work here).
                //
                // `inventory.objects` is keyed by object UID on this client, not an
                // array, and each value is a whole ObjectItem. The old branch emitted
                // the UID as the gid and the entire ObjectItem as the quantity, which
                // bloated every observation to hundreds of tokens and made inventory
                // reasoning impossible. Normalise both shapes to {gid, qty} numbers.
                if (pd && pd.inventory) {
                    const inv = pd.inventory;
                    snap.inventory = { kamas: (inv.kamas != null ? inv.kamas : null), items: [], raw_keys: null };
                    const _qty = function (v) {
                        if (typeof v === 'number') return v;
                        if (v && typeof v === 'object' && typeof v.quantity === 'number') return v.quantity;
                        const n = Number(v);
                        return isFinite(n) ? n : 1;
                    };
                    const _pushItem = function (gid, qty, uid, src) {
                        if (gid == null) return;
                        if (snap.inventory.items.length >= 120) {
                            snap.inventory.items_truncated = true;
                            return;
                        }
                        const row = { gid: gid, qty: _qty(qty) };
                        if (uid != null) row.object_uid = Number(uid);
                        // The row used to publish only gid/qty/uid, and that is exactly why
                        // the tutorial's bag step looked like "the slot exists nowhere": the
                        // slot is `item.type.possiblePositions`, which the client holds and
                        // the snapshot dropped. Measured live 2026-11-06 -- the hammer
                        // declares [1] and equips on slot 1, the quest debris declares
                        // nothing and cannot be worn, and both rows were identical here.
                        try {
                            const tpl = src && src.item ? src.item : null;
                            const tt = tpl && tpl.type ? tpl.type : null;
                            if (tt) {
                                if (tt.id != null) row.type_id = Number(tt.id);
                                if (tt.category != null) row.type_category = Number(tt.category);
                                if (tt.name) row.type_name = String(tt.name).slice(0, 40);
                                if (Object.prototype.toString.call(tt.possiblePositions)
                                        === '[object Array]') {
                                    row.possible_positions =
                                        tt.possiblePositions.slice(0, 16).map(Number);
                                }
                            }
                            if (src && src.position != null) row.position = Number(src.position);
                        } catch (eT) {}
                        snap.inventory.items.push(row);
                    };
                    let items = inv.objects || inv.items || null;
                    if (Array.isArray(items)) {
                        for (let i = 0; i < items.length; i++) {
                            const it = items[i] || {};
                            _pushItem(it.objectGID != null ? it.objectGID
                                      : (it.gid != null ? it.gid : null),
                                      it.quantity != null ? it.quantity : it.qty,
                                      it.objectUID != null ? it.objectUID : it.uid,
                                      it);
                        }
                    } else if (items && typeof items === 'object') {
                        for (const key in items) {
                            if (!Object.prototype.hasOwnProperty.call(items, key)) continue;
                            let entry = items[key];
                            if (entry && typeof entry === 'object') {
                                _pushItem(entry.objectGID != null ? entry.objectGID
                                          : (entry.gid != null ? entry.gid
                                          : (parseInt(key, 10) || null)),
                                          entry.quantity != null ? entry.quantity : entry.qty,
                                          entry.objectUID != null ? entry.objectUID
                                              : (entry.uid != null ? entry.uid : key));
                            } else {
                                _pushItem(parseInt(key, 10) || key, entry, key);
                            }
                        }
                    } else {
                        snap.inventory.raw_keys = Object.keys(inv).slice(0, 25);
                    }
                    // G2's prerequisite is a read, not a verb: to equip anything the loop
                    // first has to know what is worn and which saved sets exist. The client
                    // keeps `objects`, `equippedItems`, `presets` and `itemSets` on the same
                    // inventory class (its `moveAllItems` clears all four together), and the
                    // send side is `InventoryPresetUseMessage {presetId}`, gated on
                    // `isInFight()`/`blockPreset()` -- so a preset id is the only thing the
                    // verb needs, and it is what has never been observable here.
                    // Entry field names other than `objectGID` are NOT guessed: the first
                    // equipped entry's own keys are captured so the next live run can name
                    // them instead of a session inventing one.
                    let bag = inv;
                    if (bag.equippedItems == null && bag.presets == null
                            && typeof bag.getCorrectInventory === 'function') {
                        try { bag = bag.getCorrectInventory(bag._type) || bag; } catch (e) {}
                    }
                    let equipped = [];
                    let eq = (bag && bag.equippedItems) || null;
                    if (eq && typeof eq === 'object') {
                        for (const slot in eq) {
                            if (!Object.prototype.hasOwnProperty.call(eq, slot)) continue;
                            if (equipped.length >= 24) break;
                            const worn = eq[slot];
                            const slotNum = parseInt(slot, 10);
                            equipped.push({
                                slot: isNaN(slotNum) ? String(slot) : slotNum,
                                gid: worn && worn.objectGID != null ? Number(worn.objectGID) : null,
                                // The live ObjectItem carries objectUID (it is one of
                                // `equipped_entry_keys`), so what is worn can be named
                                // exactly instead of inferred by gid. The planner's
                                // worn set was empty without it (G62).
                                object_uid: worn && worn.objectUID != null
                                    ? Number(worn.objectUID) : null
                            });
                            if (equipped.length === 1) {
                                try {
                                    snap.inventory.equipped_entry_keys =
                                        Object.keys(worn || {}).slice(0, 30);
                                } catch (e) { snap.inventory.equipped_entry_keys = []; }
                            }
                        }
                    }
                    let presets = [];
                    let ps = (bag && bag.presets) || null;
                    if (ps && typeof ps === 'object') {
                        const plist = Array.isArray(ps) ? ps : Object.keys(ps);
                        for (let pi = 0; pi < plist.length && presets.length < 12; pi++) {
                            const pid = Array.isArray(ps) ? null : plist[pi];
                            let preset = Array.isArray(ps) ? plist[pi] : ps[pid];
                            if (preset == null) continue;
                            presets.push({
                                preset_id: pid != null ? Number(pid)
                                    : (preset.presetId != null ? Number(preset.presetId) : null),
                                name: typeof preset.name === 'string' ? preset.name.slice(0, 40) : null,
                                items: Array.isArray(preset.items) ? preset.items.length : null
                            });
                        }
                    }
                    const sets = [];
                    const isets = (bag && bag.itemSets) || null;
                    if (Array.isArray(isets)) {
                        for (let si = 0; si < isets.length && sets.length < 12; si++) {
                            const set = isets[si] || {};
                            sets.push({
                                name: typeof set.name === 'string' ? set.name.slice(0, 40) : null,
                                items: Array.isArray(set.items) ? set.items.length : null
                            });
                        }
                    }
                    snap.inventory.equipped = equipped;
                    snap.inventory.presets = presets;
                    snap.inventory.item_sets = sets;
                    // The verb is only wireable once the send guard is known too; reading it
                    // is harmless and says whether a preset could be applied at all right now.
                    try {
                        snap.inventory.preset_blocked = !!(bag && typeof bag.blockPreset === 'function'
                            && bag.blockPreset());
                    } catch (e) {}
                    try {
                        snap.inventory.in_fight_inventory = !!(bag &&
                            typeof bag.isInFight === 'function' && bag.isInFight());
                    } catch (e) {}
                }
                // Compact server-measured market rows. The page cache only ever
                // holds values the server sent; the pointer model needs the gid,
                // average and a few listing uids/prices, not the whole table.
                try {
                    const priceRows = [];
                    const priceGids = Object.keys(__PriceCache.listings || {}).slice(0, 20);
                    for (let pri = 0; pri < priceGids.length; pri++) {
                        const pgid = Number(priceGids[pri]);
                        const prows = (__PriceCache.listings[pgid] || []).slice(0, 5)
                            .map(function (row) {
                                return { uid: row.uid, price: row.price,
                                         quantity: row.quantity };
                            });
                        priceRows.push({
                            gid: pgid,
                            avg: __PriceCache.average[pgid] != null
                                ? __PriceCache.average[pgid] : null,
                            listings: prows
                        });
                    }
                    if (priceRows.length < 20 && __PriceCache.average) {
                        const avgKeys = Object.keys(__PriceCache.average).slice(0, 20 - priceRows.length);
                        for (let avi = 0; avi < avgKeys.length; avi++) {
                            const agid = Number(avgKeys[avi]);
                            if (!__PriceCache.listings || !__PriceCache.listings[agid]) {
                                priceRows.push({
                                    gid: agid,
                                    avg: __PriceCache.average[agid],
                                    listings: []
                                });
                            }
                        }
                    }
                    snap.prices = priceRows;
                } catch (ePrice) { snap.prices = []; }
            } catch(err) {
                snap.error = err.toString();
            }
            return snap;
        };

        // Exposed so the host can attach the game state to every directive
        // response. Without this the Python recorder logs `observation: null`
        // for every action, which is the difference between "the bot moved" and
        // "the bot moved because it was standing on cell 402 at 120 HP with a
        // fight open". Cheap: one object build, no DOM walk.
        window.__agentSnapshot = _agentSnapshot;
        // The FarmBot block above is a separate scope: its calls to
        // _agentSnapshot/_challenges/_battleLog by bare name threw
        // ReferenceError at every fight end (measured live: session counters
        // frozen, last_fight_end null). Expose them beside the snapshot so
        // out-of-scope callers go through window, like __agentSnapshot does.
        window.__agentChallengeList = _challenges;
        window.__agentBattleLog = _battleLog;

        // ------------------------------------------------------------------
        // __DofusRecorder — log everything a human does.
        //
        // The point is one 10-minute session on a clean account that yields a
        // complete trace: every message the client sent, every click, every key,
        // every state change. That trace is what tells us which hooks exist and
        // how the real flows (create account -> login -> move -> fight -> loot ->
        // market) are sequenced, instead of guessing method names.
        //
        // PRIVACY, non-negotiable: input *values* are never read. A password or
        // an account name typed into a field is not logged, only the fact that a
        // field was used. Everything else is game state.
        // ------------------------------------------------------------------
        const __Rec = {
            enabled: false,
            sessionId: null,
            startedAt: 0,
            seq: 0,
            counts: {},
            lastState: null,
            _hooks: [],
            _timer: null,

            _post: function(event) {
                try {
                    if (window.chrome && window.chrome.webview) {
                        window.chrome.webview.postMessage({
                            type: 'PLAY_LOG',
                            session: this.sessionId,
                            seq: this.seq++,
                            at: Date.now(),
                            event: event
                        });
                    }
                } catch (e) {}
                const k = event.kind;
                this.counts[k] = (this.counts[k] || 0) + 1;
            },

            start: function(label) {
                if (this.enabled) return this.status();
                this.enabled = true;
                this.startedAt = Date.now();
                this.sessionId = (label || 'play') + '-' + new Date().toISOString().replace(/[:.]/g, '-');
                this.seq = 0;
                this.counts = {};
                this.lastState = null;
                this._post({ kind: 'session_start', label: label || 'play',
                             ua: navigator.userAgent, href: String(location.href).slice(0, 200),
                             screen: { w: screen.width, h: screen.height } });
                this._hookNetwork();
                this._hookDom();
                this._hookConsole();
                this._pollState();
                console.log('[Recorder] recording as ' + this.sessionId);
                return this.status();
            },

            stop: function() {
                if (!this.enabled) return this.status();
                this._post({ kind: 'session_stop', counts: this.counts });
                this.enabled = false;
                for (let i = 0; i < this._hooks.length; i++) {
                    try { this._hooks[i](); } catch (e) {}
                }
                this._hooks = [];
                if (this._timer) { clearInterval(this._timer); this._timer = null; }
                console.log('[Recorder] stopped');
                return this.status();
            },

            status: function() {
                return {
                    enabled: this.enabled,
                    session: this.sessionId,
                    seconds: this.startedAt ? Math.round((Date.now() - this.startedAt) / 1000) : 0,
                    counts: this.counts
                };
            },

            // The API surface, written straight to the trace (not through
            // _shrink: this one is meant to be big).
            probe: function(tag) {
                let report = null;
                try { report = window.__DofusProbe ? window.__DofusProbe() : null; } catch (e) {}
                try {
                    if (window.chrome && window.chrome.webview) {
                        window.chrome.webview.postMessage({
                            type: 'PLAY_LOG', session: this.sessionId,
                            seq: this.seq++, at: Date.now(),
                            event: { kind: 'probe', tag: tag || null, report: report }
                        });
                    }
                } catch (e) {}
                return report;
            },

            // -- network: every message the client sends is an action --------
            _hookNetwork: function() {
                const self = this;
                const cm = (window.dofus && window.dofus.connectionManager) || null;
                if (!cm) {
                    // The connection manager appears after login; retry until it does.
                    let tries = 0;
                    const iv = setInterval(function() {
                        tries++;
                        if (window.dofus && window.dofus.connectionManager) {
                            clearInterval(iv);
                            self._hookNetwork();
                        } else if (tries > 600) { clearInterval(iv); }
                    }, 500);
                    this._hooks.push(function() { clearInterval(iv); });
                    return;
                }
                if (cm.__recorderHooked) return;
                cm.__recorderHooked = true;

                // Outgoing: movement, fight actions, item use, market ops, chat.
                // Both entry points exist on this client and the login path does
                // not use the one we wrapped first, which is why an earlier trace
                // had no `send` events at all.
                const sendMethods = ['sendMessage', 'send'];
                for (let s = 0; s < sendMethods.length; s++) {
                    (function(method) {
                        const original = cm[method];
                        if (typeof original !== 'function') return;
                        cm[method] = function(name, params) {
                            try {
                                self._post({ kind: 'send', via: method, name: String(name),
                                             args: self._shrink(params) });
                            } catch (e) {}
                            return original.apply(this, arguments);
                        };
                        self._hooks.push(function() { cm[method] = original; });
                    })(sendMethods[s]);
                }

                // The connect call itself: what address does the client think it
                // is dialling? Everything upstream of this (appInfo.server,
                // config.json, serversData) is guesswork until this is recorded.
                if (typeof cm.connect === 'function') {
                    const origConnect = cm.connect;
                    cm.connect = function() {
                        try {
                            self._post({ kind: 'connect', args: self._shrink(
                                Array.prototype.slice.call(arguments)) });
                        } catch (e) {}
                        return origConnect.apply(this, arguments);
                    };
                    self._hooks.push(function() { cm.connect = origConnect; });
                }

                // Incoming: what the server told us. This client keeps its
                // handlers in `eventHandlers` (confirmed by the probe); the other
                // names are kept as fallbacks for older builds.
                let registry = cm.eventHandlers || cm._handlers || cm.handlers
                    || cm._messageHandlers || null;
                if (registry && typeof registry === 'object') {
                    const wrapped = {};
                    const names = Object.keys(registry);
                    for (let i = 0; i < names.length; i++) {
                        (function(name, handlers) {
                            if (!handlers) return;
                            const isArray = Object.prototype.toString.call(handlers) === '[object Array]';
                            const list = isArray ? handlers : [handlers];
                            const out = [];
                            for (let j = 0; j < list.length; j++) {
                                (function(fn) {
                                    if (typeof fn !== 'function') { out.push(fn); return; }
                                    out.push(function(msg) {
                                        // Market prices land here before anything
                                        // else can use them; the recorder post is
                                        // capped, the cache is not.
                                        try {
                                            if (name === 'ObjectAveragePricesMessage'
                                                || name === 'ExchangeBidHouseInListAddedMessage') {
                                                __PriceCache.absorb(name, msg);
                                            }
                                        } catch (e) {}
                                        try { self._post({ kind: 'recv', name: name,
                                                           args: self._shrink(msg, 6000) }); } catch (e) {}
                                        return fn.apply(this, arguments);
                                    });
                                })(list[j]);
                            }
                            wrapped[name] = isArray ? out : out[0];
                        })(names[i], registry[names[i]]);
                    }
                    // Write back to the property we actually wrapped: assigning
                    // to `_handlers` while the client reads `eventHandlers` left
                    // the game dispatching to the originals and produced no
                    // incoming events in the trace.
                    if (cm.eventHandlers === registry) cm.eventHandlers = wrapped;
                    else if (cm._handlers === registry) cm._handlers = wrapped;
                    else if (cm.handlers === registry) cm.handlers = wrapped;
                    else cm._messageHandlers = wrapped;
                    self._post({ kind: 'hook_report', incoming: true, names: names.length,
                                 slot: cm.eventHandlers === wrapped ? 'eventHandlers' : 'other' });
                } else {
                    self._post({ kind: 'hook_report', incoming: false,
                                 note: 'no message registry found; outgoing only',
                                 cmKeys: Object.keys(cm).slice(0, 40) });
                }
            },

            // -- console: what the app says about itself --------------------
            // The loader announces every version decision here ("Looking for
            // update", "Update available: true"). Without these lines a blocked
            // launch is invisible: the dialog is native, the cause is a log.
            _hookConsole: function() {
                const self = this;
                if (console.__recorderHooked) return;
                console.__recorderHooked = true;
                const levels = ['log', 'info', 'warn', 'error'];
                const originals = {};
                for (let i = 0; i < levels.length; i++) {
                    (function(level) {
                        const original = console[level];
                        originals[level] = original;
                        console[level] = function() {
                            if (!self._inConsole) {
                                self._inConsole = true;
                                try {
                                    const parts = [];
                                    for (let j = 0; j < arguments.length; j++) {
                                        let a = arguments[j];
                                        try { parts.push(typeof a === 'string' ? a : JSON.stringify(a)); }
                                        catch (e) { parts.push(String(a)); }
                                    }
                                    self._post({ kind: 'console', level: level,
                                                 text: parts.join(' ').slice(0, 500) });
                                } catch (e) {} finally { self._inConsole = false; }
                            }
                            try { return original.apply(console, arguments); } catch (e) {}
                        };
                    })(levels[i]);
                }
                this._hooks.push(function() {
                    for (const k in originals) {
                        if (Object.prototype.hasOwnProperty.call(originals, k)) console[k] = originals[k];
                    }
                    console.__recorderHooked = false;
                });
            },

            // -- DOM: clicks and keys, never values --------------------------
            _hookDom: function() {
                const self = this;
                const clickHandler = function(ev) {
                    if (!self.enabled) return;
                    const t = ev.target || {};
                    self._post({
                        kind: 'click',
                        tag: (t.tagName || '').toLowerCase(),
                        id: t.id || null,
                        cls: (typeof t.className === 'string' ? t.className : '').slice(0, 80),
                        x: ev.clientX, y: ev.clientY,
                        // The cell under the pointer is the one piece of game
                        // meaning a raw click has.
                        cell: self._cellAt(ev.clientX, ev.clientY)
                    });
                };
                const keyHandler = function(ev) {
                    if (!self.enabled) return;
                    const t = ev.target || {};
                    self._post({
                        kind: 'key',
                        key: ev.key,
                        code: ev.code,
                        tag: (t.tagName || '').toLowerCase(),
                        id: t.id || null,
                        // Deliberately NOT ev.target.value.
                        typed: (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA')
                    });
                };
                const visHandler = function() {
                    if (!self.enabled) return;
                    self._post({ kind: 'visibility', hidden: !!document.hidden });
                };
                // -- Ctrl + right click: walk to the cell under the pointer -------
                // The host never sees mouse events over the game: WebView2 is its own
                // window and Chromium consumes them ("the browser is the entire client
                // surface", WebView2ClientForm.cs:666), so this belongs in the page. The
                // pixel->cell transform is the one the recorder already uses for clicks
                // (`_cellAt`, which asks isoEngine), so no new calibration exists or is
                // needed -- the click says the cell, the walk asks for that cell id, which
                // is how the agent navigates everywhere else (`_movePlayerOnMap`).
                let chip = null;
                const lastShown = null;
                function chipFor(show) {
                    if (!chip && show) {
                        chip = document.createElement('div');
                        chip.id = '__farmbot_cell_hint';
                        chip.style.position = 'fixed';
                        chip.style.zIndex = '999999';
                        chip.style.pointerEvents = 'none';   // never eat the click it labels
                        chip.style.padding = '1px 6px';
                        chip.style.borderRadius = '8px';
                        chip.style.fontFamily = '-apple-system, "Segoe UI", Roboto, sans-serif';
                        chip.style.fontSize = '11px';
                        chip.style.fontWeight = 'bold';
                        chip.style.background = 'rgba(15,23,42,0.85)';
                        chip.style.color = '#e2e8f0';
                        chip.style.display = 'none';
                        document.body.appendChild(chip);
                    }
                    return chip;
                }
                const moveHandler = function(ev) {
                    if (ev.button !== 2 || !ev.ctrlKey) return;   // left/right without Ctrl: game's own
                    let cell = self._cellAt(ev.clientX, ev.clientY);
                    const hint = chipFor(cell != null);
                    if (hint) {
                        hint.textContent = cell == null ? 'no cell here' : ('cell ' + cell);
                        hint.style.display = 'block';
                        hint.style.left = (ev.clientX + 14) + 'px';
                        hint.style.top = (ev.clientY + 14) + 'px';
                    }
                };
                const downHandler = function(ev) {
                    if (ev.button !== 2 || !ev.ctrlKey) return;
                    ev.preventDefault();
                    ev.stopPropagation();
                    let cell = self._cellAt(ev.clientX, ev.clientY);
                    const iso = window.isoEngine;
                    if (cell == null || !iso || typeof iso._movePlayerOnMap !== 'function') {
                        const hint = chipFor(true);
                        if (hint) hint.textContent = cell == null ? 'no cell under pointer'
                                                                  : 'no map engine';
                        return;
                    }
                    // Recorded on the same channel as every other interaction, so a manual
                    // move is visible to the daemon and the replay instead of looking like
                    // the character moved on its own.
                    self._post({ kind: 'goto', cell: cell, x: ev.clientX, y: ev.clientY });
                    iso._movePlayerOnMap(cell, false, function(err) {
                        self._post({ kind: 'goto_result', cell: cell,
                                     error: err ? String(err).slice(0, 200) : null });
                        const h = chipFor(true);
                        if (h) h.textContent = err ? ('walk failed: ' + String(err).slice(0, 40))
                                                   : ('walking to ' + cell);
                    });
                };
                const menuHandler = function(ev) {
                    // Only the Ctrl chord is ours; a plain right-click stays exactly as
                    // the game handles it today.
                    if (ev.ctrlKey) ev.preventDefault();
                };
                const leaveHandler = function() {
                    if (chip) chip.style.display = 'none';
                };

                document.addEventListener('click', clickHandler, true);
                document.addEventListener('keydown', keyHandler, true);
                document.addEventListener('visibilitychange', visHandler);
                // Capture phase, so the game's own handlers see the event first and the
                // chord only steals the click when Ctrl is held.
                document.addEventListener('mousemove', moveHandler, true);
                document.addEventListener('mousedown', downHandler, true);
                document.addEventListener('contextmenu', menuHandler, true);
                document.addEventListener('mouseleave', leaveHandler, true);
                this._hooks.push(function() {
                    document.removeEventListener('click', clickHandler, true);
                    document.removeEventListener('keydown', keyHandler, true);
                    document.removeEventListener('visibilitychange', visHandler);
                    document.removeEventListener('mousemove', moveHandler, true);
                    document.removeEventListener('mousedown', downHandler, true);
                    document.removeEventListener('contextmenu', menuHandler, true);
                    document.removeEventListener('mouseleave', leaveHandler, true);
                    if (chip && chip.parentNode) chip.parentNode.removeChild(chip);
                });
            },

            _cellAt: function(x, y) {
                try {
                    const ie = window.isoEngine;
                    if (ie && typeof ie.getCellFromPixel === 'function') return ie.getCellFromPixel(x, y);
                    if (ie && typeof ie.getCellIdFromMousePosition === 'function') return ie.getCellIdFromMousePosition(x, y);
                    if (ie && ie.mapPos && typeof ie.mapPos.getCellId === 'function') return ie.mapPos.getCellId(x, y);
                } catch (e) {}
                return null;
            },

            // -- state deltas: position, hp, kamas, xp, fights ----------------
            _pollState: function() {
                const self = this;
                this._timer = setInterval(function() {
                    if (!self.enabled) return;
                    let snap;
                    try { snap = _agentSnapshot(); } catch (e) { return; }
                    const now = {
                        map: snap.position && snap.position.map_id,
                        cell: snap.position && snap.position.cell,
                        hp: snap.hp && snap.hp.life,
                        max: snap.hp && snap.hp.max,
                        xp: snap.xp,
                        level: snap.xp_level,
                        kamas: snap.kamas,
                        fight: snap.farm_state && snap.farm_state.inFight,
                        inv: snap.inventory && snap.inventory.items ? snap.inventory.items.length : null
                    };
                    const prev = self.lastState;
                    self.lastState = now;
                    if (!prev) { self._post({ kind: 'state', state: now }); return; }
                    const diff = {};
                    let changed = false;
                    for (const k in now) {
                        if (!Object.prototype.hasOwnProperty.call(now, k)) continue;
                        if (now[k] !== prev[k]) { diff[k] = { from: prev[k], to: now[k] }; changed = true; }
                    }
                    if (changed) {
                        // A map change is the most informative single event: it
                        // is the edge the world graph is built from.
                        if (diff.map) self._post({ kind: 'map_change', from: prev.map, to: now.map, cell: now.cell });
                        if (diff.fight) self._post({ kind: now.fight ? 'fight_start' : 'fight_end', state: now });
                        self._post({ kind: 'state_delta', diff: diff, state: now });
                    }
                }, 500);
                this._hooks.push(function() { clearInterval(self._timer); });
            },

            // Keep a message small enough to survive the bridge without
            // exploding on a circular object graph.
            //
            // The cap is per direction: outgoing calls are small and a 600-char
            // preview is plenty, but incoming map state (actors, NPCs,
            // interactive elements) is the payload the client verbs are written
            // against -- truncating it at 600 left us with `_truncated: true` and
            // no NPC ids at all. Incoming gets a much larger budget.
            _shrink: function(value, cap) {
                const limit = cap || 600;
                try {
                    const text = JSON.stringify(value);
                    if (text && text.length <= limit) return value;
                    if (text) return { _truncated: true, length: text.length,
                                       preview: text.slice(0, limit) };
                } catch (e) {
                    return { _unserialisable: String(e) };
                }
                return null;
            }
        };

        window.__DofusRecorder = __Rec;

        // Auto-start: a session that has to be switched on by hand is a session
        // that is not recorded when it matters. `localStorage.recorderOff = '1'`
        // disables it for a machine that must not log.
        try {
            if (localStorage.getItem('recorderOff') !== '1') {
                setTimeout(function() {
                    try { __Rec.start('auto'); } catch (e) {
                        console.log('[Recorder] autostart failed: ' + e);
                    }
                    // Probe twice: once immediately (pre-login surface) and once
                    // after the game has had time to build its world, so the
                    // trace shows what exists at each stage.
                    setTimeout(function() { try { __Rec.probe('early'); } catch (e) {} }, 2000);
                    setTimeout(function() { try { __Rec.probe('loaded'); } catch (e) {} }, 25000);
                }, 1500);
            }
        } catch (e) {}

        // ------------------------------------------------------------------
        // __DofusProbe — one call, the whole API surface we have to code against.
        // ------------------------------------------------------------------
        window.__DofusProbe = function() {
            function shape(obj, depth) {
                if (!obj) return null;
                const out = { type: typeof obj, keys: [] };
                try {
                    let keys = Object.keys(obj);
                    out.keys = keys.slice(0, 60);
                    out.functions = keys.filter(function(k) {
                        try { return typeof obj[k] === 'function'; } catch (e) { return false; }
                    }).slice(0, 60);
                    out.count = keys.length;
                } catch (e) { out.error = String(e); }
                if (depth > 0 && obj) {
                    out.children = {};
                    const kids = ['playerData', 'isoEngine', 'dofus', 'gui', 'connectionManager',
                                'actorManager', 'mapData', 'mapPos', 'fighter', 'character',
                                'inventory', 'spells', 'inventoryViewer', 'chat'];
                    for (let i = 0; i < kids.length; i++) {
                        const name = kids[i];
                        try {
                            if (obj[name] !== undefined) out.children[name] = shape(obj[name], depth - 1);
                        } catch (e) {}
                    }
                }
                return out;
            }
            const report = {
                at: Date.now(),
                href: String(location.href).slice(0, 200),
                ua: navigator.userAgent,
                globals: {
                    gui: shape(window.gui, 2),
                    dofus: shape(window.dofus, 2),
                    isoEngine: shape(window.isoEngine, 2),
                    farmbot: !!window.__FarmBot,
                    agentDirective: typeof window.__agentDirective
                },
                snapshot: null,
                map: null,
                dom: { canvases: document.getElementsByTagName('canvas').length,
                       iframes: document.getElementsByTagName('iframe').length,
                       inputs: document.getElementsByTagName('input').length }
            };
            try { report.snapshot = _agentSnapshot(); } catch (e) { report.snapshotError = String(e); }
            // Where the client thinks the game server is. Without this the only
            // symptom of a wrong target is a bare LOGIN_ERROR.
            try {
                let sd = null;
                try { sd = JSON.parse(JSON.stringify(window.gui && window.gui.serversData)); } catch (e) { sd = String(e); }
                report.server = {
                    appInfoServer: (window.appInfo && window.appInfo.server) || null,
                    appInfoVersion: (window.appInfo && window.appInfo.version) || null,
                    buildVersion: window.buildVersion || null,
                    serversData: JSON.stringify(sd).slice(0, 800),
                    connectionState: (window.dofus && window.dofus.connectionManager)
                        ? (window.dofus.connectionManager.connectionState || null) : null
                };
            } catch (e) { report.serverError = String(e); }
            try {
                const ie = window.isoEngine;
                if (ie && ie.mapData) {
                    report.map = {
                        id: ie.mapData.mapId || ie.currentMapId || null,
                        cells: (ie.mapData.cells || []).length,
                        neighbours: ie.mapData.topNeighbourId != null ? {
                            top: ie.mapData.topNeighbourId, bottom: ie.mapData.bottomNeighbourId,
                            left: ie.mapData.leftNeighbourId, right: ie.mapData.rightNeighbourId
                        } : null,
                        cellKeys: (ie.mapData.cells && ie.mapData.cells[0])
                            ? Object.keys(ie.mapData.cells[0]) : null
                    };
                }
            } catch (e) { report.mapError = String(e); }
            try { console.log('[Probe] ' + JSON.stringify(report)); } catch (e) {}
            return report;
        };


        const _agentCommander = function(action) {
            try {
                if (typeof window.__executeCommanderDirective === 'function') {
                    const raw = window.__executeCommanderDirective({ action: action });
                    try { return JSON.parse(raw); } catch(e) { return { status: 'ok', action: action }; }
                }
            } catch(err) { return { status: 'error', message: err.toString() }; }
            return { status: 'error', message: '__executeCommanderDirective unavailable' };
        };

        // Every NPC actor on the current map.
        //
        // Two things were wrong before this existed. The actor manager is on
        // `window.actorManager` (the bundle uses it that way in eight places), and the
        // id in NpcGenericActionRequestMessage is the actor's `contextualId` — the
        // bundle sends `npcId: l.contextualId` — not the template npcId the quest
        // objective carries. Sending the template id talks to nobody.
        const _listNpcActors = function () {
            const am = window.actorManager
                || (window.isoEngine && window.isoEngine.actorManager) || null;
            const actors = (am && am.actors) || null;
            const out = [];
            if (!actors) return out;
            for (const k in actors) {
                if (!Object.prototype.hasOwnProperty.call(actors, k)) continue;
                const a = actors[k] || {};
                const d = a.data || {};
                const si = d.staticInfos || a.staticInfos || {};
                // The actor's template id lives on `data.npcId`: the bundle's own
                // isNPC() and getActorFromNpcId() both read it there. `staticInfos`
                // exists on some builds but not this one, which is why this list was
                // always empty and the map looked NPC-less.
                let template = d.npcId != null ? d.npcId
                    : (si.npcId != null ? si.npcId : (a.npcId != null ? a.npcId : null));
                if (template == null || Number(template) <= 0) continue;
                // The actor is constructed with `actorId` = contextual id; it has
                // no `contextualId` or `id` property. Sending the template id (or
                // undefined) in NpcGenericActionRequestMessage talks to nobody.
                const cid = a.actorId != null ? a.actorId
                    : (d.contextualId != null ? d.contextualId
                    : (a.contextualId != null ? a.contextualId
                    : (a.id != null ? a.id : k)));
                const npcData = d.npcData || null;
                // The resolved name lives on npcData.nameId (already a UI string
                // on this build, measured live: "Master Jedo"); si.name/d.name
                // are absent, which left every snapshot NPC nameless.
                let npcName = (npcData && typeof npcData.nameId === 'string')
                    ? npcData.nameId
                    : (si.name || d.name || a.name || null);
                // The client paints quest icons in a.icons[1] (ICON_CATEGORY_ENUM.QUEST).
                // Symbols include 'questClip' (exclamation point / available quest)
                // and 'questObjectiveClip' (question mark / quest objective turn-in).
                if (!a.__questFlagHooked && typeof a.addQuestIcon === 'function') {
                    a.__questFlagHooked = true;
                    const origAQ = a.addQuestIcon;
                    a.addQuestIcon = function(qflag) {
                        try { this._questFlag = qflag; } catch(e) {}
                        return origAQ.apply(this, arguments);
                    };
                }
                const iconMap = (a.icons && a.icons[1]) || {};
                const iconKeys = Object.keys(iconMap);
                const qf = a._questFlag || d.questFlag || a.questFlag
                    || (window.__mapQuestFlags && (window.__mapQuestFlags[cid] || window.__mapQuestFlags[Number(cid)]))
                    || null;
                const toStart = (qf && Array.isArray(qf.questsToStartId)) ? qf.questsToStartId : [];
                const toValid = (qf && Array.isArray(qf.questsToValidId)) ? qf.questsToValidId : [];
                const hasExclamation = toStart.length > 0 || iconKeys.some(function(k) { return k.indexOf('Objective') === -1; });
                const hasQuestion = toValid.length > 0 || iconKeys.some(function(k) { return k.indexOf('Objective') >= 0; });
                const hasQuest = (iconKeys.length > 0) || (toStart.length > 0) || (toValid.length > 0);
                out.push({
                    templateId: Number(template),
                    contextualId: Number(cid),
                    cell: a.cellId != null ? a.cellId : (a.position && a.position.cell),
                    name: typeof npcName === 'string' ? npcName.slice(0, 60) : null,
                    has_quest: hasQuest,
                    has_exclamation: hasExclamation,
                    has_question: hasQuestion,
                    quests_to_start: toStart,
                    quests_to_valid: toValid
                });
            }
            return out;
        };

        const _findNpcActor = function (templateId) {
            const list = _listNpcActors();
            const seen = [];
            for (let i = 0; i < list.length; i++) seen.push(list[i].templateId);
            // The client has a purpose-built lookup (the bundle calls
            // `window.actorManager.getActorFromNpcId(npcId)`), so prefer it over a scan.
            if (templateId != null) {
                const am = window.actorManager
                    || (window.isoEngine && window.isoEngine.actorManager) || null;
                if (am && typeof am.getActorFromNpcId === 'function') {
                    try {
                        const hit = am.getActorFromNpcId(Number(templateId));
                        if (hit) {
                            const hd = hit.data || {};
                            const hcid = hit.actorId != null ? hit.actorId
                                : (hd.contextualId != null ? hd.contextualId
                                : (hit.contextualId != null ? hit.contextualId : hit.id));
                            return {
                                actor: {
                                    templateId: hd.npcId != null ? Number(hd.npcId) : Number(templateId),
                                    contextualId: hcid != null ? Number(hcid) : null,
                                    cell: hit.cellId != null ? hit.cellId : (hit.position && hit.position.cell),
                                    isNpc: typeof hit.isNPC === 'function' ? !!hit.isNPC() : null
                                },
                                seen: seen, all: list
                            };
                        }
                    } catch (e) {}
                }
                for (let j = 0; j < list.length; j++) {
                    if (Number(list[j].templateId) === Number(templateId)) {
                        return { actor: list[j], seen: seen, all: list };
                    }
                }
                return { actor: null, seen: seen, all: list };
            }
            return { actor: list.length ? list[0] : null, seen: seen, all: list };
        };

        // Same grid the bundle uses (getMapPointFromCellId). Two cells are
        // neighbours when their grid points differ by one on each axis at most;
        // diagonal neighbours included, because the client allows diagonal steps.
        const _cellsAdjacent = function (a, b) {
            const point = function (cell) {
                const t = Number(cell) % 14 - Math.floor(Number(cell) / 28);
                return { x: t + 19, y: t + Math.floor(Number(cell) / 14) };
            };
            const pa = point(a), pb = point(b);
            return Math.max(Math.abs(pa.x - pb.x), Math.abs(pa.y - pb.y)) === 1;
        };

        // The bundle reads the player's map from `gui.playerData.position.mapId`;
        // `isoEngine.mapData.mapId` is absent on this build. A null npcMapId makes
        // the server ignore a talk request, so this must be the same source the
        // client itself uses.
        const _currentMapId = function () {
            try {
                const pd = window.gui && window.gui.playerData;
                if (pd && pd.position && pd.position.mapId != null) {
                    return Number(pd.position.mapId);
                }
                const mr = window.isoEngine && window.isoEngine.mapRenderer;
                if (mr && mr.map && mr.map.id != null) return Number(mr.map.id);
            } catch (e) {}
            return null;
        };

        // Dialog and monster-group observation.
        //
        // A dialog is a choice, not a button: the server sends a question and a
        // list of replies, and only one of them advances the objective. Choosing
        // by index works, but an index means nothing to a policy that has to
        // understand the text, and it breaks as soon as the reply order changes.
        // The client already holds the resolved strings -- `npcDialogUi` gets the
        // formatted question and replies from `nextQuestionAsync`, while
        // `npcDialogHandler` holds the server reply ids -- so expose both,
        // aligned by index, and never re-resolve text ids here.
        const _agentPlainText = function (value) {
            if (value == null) return null;
            let t = String(value);
            // Strip markup before decoding entities: a decoded `&lt;` would
            // otherwise look like a tag to the next pass.
            t = t.replace(/<br\s*\/?>/gi, ' ')
                 .replace(/<\/(p|div|li)>/gi, ' ')
                 .replace(/<[^>]*>/g, '');
            t = t.replace(/&nbsp;/gi, ' ')
                 .replace(/&lt;/gi, '<')
                 .replace(/&gt;/gi, '>')
                 .replace(/&quot;/gi, '"')
                 .replace(/&#39;|&apos;/gi, "'")
                 .replace(/&amp;/gi, '&')
                 .replace(/&#(x?[0-9a-f]+);/gi, function (m, code) {
                     const n = (code[0] === 'x' || code[0] === 'X')
                         ? parseInt(code.slice(1), 16) : parseInt(code, 10);
                     return isNaN(n) ? m : String.fromCharCode(n);
                 });
            return t.replace(/\s+/g, ' ').trim();
        };
        const _agentNormalizeText = function (value) {
            let t = _agentPlainText(value);
            if (t == null) return null;
            try {
                t = t.normalize('NFD').replace(/[\u0300-\u036f]/g, '');
            } catch (e) {}
            return t.toLowerCase();
        };
        // Dialog-state versioning for capture consumers: the handler's dialog
        // objects update asynchronously (server packet -> handler -> view), so
        // a snapshot taken in the same turn as a talk/reply routinely shows
        // the PREVIOUS page. seq increments on every content change and
        // age_ms says how long the current page has stood, so a capture taken
        // before dispatch can tell fresh dialog from stale dialog instead of
        // training on the lag.
        let _agentDialogSeq = 0;
        let _agentDialogKey = null;
        let _agentDialogAt = 0;
        const _agentDialogInfo = function () {
            const pd = (window.gui && window.gui.playerData) || null;
            const ui = (window.gui && window.gui.npcDialogUi) || null;
            const handler = (window.gui && window.gui.npcDialogHandler) || null;
            // The ids and the texts live on different objects: the handler
            // receives `replyIds` from NpcDialogCreationMessage, the view
            // receives the formatted strings. Prefer a populated list.
            const ids = (handler && handler.replyIds && handler.replyIds.length)
                ? handler.replyIds
                : ((ui && ui.replyIds && ui.replyIds.length)
                    ? ui.replyIds
                    : ((handler && handler.replyIds) || (ui && ui.replyIds) || null));
            const texts = (ui && ui.replies) ? ui.replies : [];
            const npcData = (handler && handler.npcData) || (ui && ui.npcData) || null;
            return {
                in_dialog: !!(pd && pd.isInDialog),
                ui: ui,
                handler: handler,
                ids: ids,
                texts: texts,
                message: (ui && ui.currentMsg != null)
                    ? _agentPlainText(ui.currentMsg) : null,
                raw_msg: (ui && ui.currentMsg != null) ? ui.currentMsg : null,
                name_id: (ui && ui.npcName != null) ? ui.npcName
                    : (npcData && npcData.nameId != null ? npcData.nameId : null),
                npc_id: (npcData && npcData.id != null) ? Number(npcData.id) : null
            };
        };
        // Resolve what the policy read back to the index the client sends. Kept
        // separate from the handler so the same rule is testable offline.
        const _agentReplyIndexForText = function (text) {
            const ui = (window.gui && window.gui.npcDialogUi) || null;
            const texts = (ui && ui.replies) || [];
            const wantText = _agentNormalizeText(text);
            const hits = [];
            for (let i = 0; i < texts.length; i++) {
                if (_agentNormalizeText(texts[i]) === wantText) hits.push(i);
            }
            return { hits: hits, count: texts.length, texts: texts };
        };
        // Turn a named reply into the index to send, or the reason not to send.
        //
        // A dialog page can move between the read that planned the reply and the
        // call that sends it: live 2026-10-30, 37 of 40 "no dialog reply matches"
        // refusals were answered by a page offering exactly one reply -- the
        // plan's text named the page before. One choice has no branch to guess
        // wrong, so take it and report the substitution; with several choices the
        // live text is the only evidence of which is which, so refuse rather than
        // pick "Non, merci" for "Oui".
        const _agentReplyPlan = function (args, resolved) {
            const hits = (resolved && resolved.hits) || [];
            let count = Number((resolved && resolved.count) || 0);
            const texts = (resolved && resolved.texts) || [];
            if (!args || args.reply_text == null) {
                return { want: 0, fallback: null, error: null, data: null };
            }
            if (!hits.length) {
                if (count === 1) {
                    return { want: 0, error: null, data: null,
                             fallback: { asked_text: String(args.reply_text),
                                         live_text: texts[0] != null
                                             ? String(texts[0]) : null } };
                }
                const elemWords = {
                    earth: ['terre', 'force', 'earth', 'strength', 'tierra', 'fuerza', 'erde'],
                    fire: ['feu', 'flamme', 'intelligence', 'fire', 'flame', 'fuego', 'feuer'],
                    water: ['eau', 'chance', 'water', 'luck', 'agua', 'suerte', 'wasser'],
                    air: ['air', 'agilite', 'agility', 'aire', 'agilidad', 'vent', 'wind', 'luft']
                };
                const elemIndices = {};
                for (let ti = 0; ti < texts.length; ti++) {
                    const normT = String(texts[ti] || '').toLowerCase();
                    for (const elKey in elemWords) {
                        const kws = elemWords[elKey];
                        for (let ki = 0; ki < kws.length; ki++) {
                            if (normT.indexOf(kws[ki]) !== -1) {
                                elemIndices[elKey] = ti;
                                break;
                            }
                        }
                    }
                }
                const foundElems = Object.keys(elemIndices);
                if (foundElems.length >= 2) {
                    const pd = window.gui && window.gui.playerData;
                    const chars = (pd && pd.characters && pd.characters.mainCharacter
                        && pd.characters.mainCharacter.characteristics) || null;
                    const cStats = (typeof _agentExtractStats === 'function') ? _agentExtractStats(chars) : {};
                    const wantedElem = (typeof _agentPrimaryElement === 'function') ? _agentPrimaryElement(cStats, pd) : 'earth';
                    const pickIdx = (elemIndices[wantedElem] != null) ? elemIndices[wantedElem] : elemIndices[foundElems[0]];
                    return { want: pickIdx, error: null, data: null,
                             fallback: { asked_text: String(args.reply_text),
                                         live_text: texts[pickIdx],
                                         reason: 'elemental build choice (' + wantedElem + ')' } };
                }
                return { want: null, fallback: null,
                         error: 'no dialog reply matches the given text',
                         data: { reply_text: args.reply_text, reply_count: count } };
            }
            if (hits.length > 1) {
                return { want: null, fallback: null,
                         error: 'the given reply text matches ' + hits.length + ' replies',
                         data: { reply_text: args.reply_text, candidates: hits } };
            }
            if (args.reply !== undefined && parseInt(args.reply, 10) !== hits[0]) {
                return { want: null, fallback: null,
                         error: 'reply and reply_text point at different choices',
                         data: { reply: args.reply, reply_text_index: hits[0] } };
            }
            return { want: hits[0], fallback: null, error: null, data: null };
        };
        // A quest offer is a LINK, not a reply. The served bundle says so in one place: the dialog
        // view parses /<a\shref=['"](.*?)['"]\s*>(.*?)<\/a>/gi out of the question text and hands
        // each href to `_linkHandler`, which splits on "," and knows exactly three payloads --
        // `startquest,<questId>` (sends QuestStartRequestMessage, then closes),
        // `validateobjective,<questId>,<objectiveId>` (sends QuestObjectiveValidationMessage, then
        // closes) and `map,<worldX>,<worldY>` (moves the compass). The published `message` has every
        // tag stripped, so an offer the client renders as a clickable word is invisible to the
        // policy -- and 212 of 212 live quest-start attempts were answered with a packet the client
        // never sends for a start (KNOWN_GAPS G32). This is a read: nothing here sends anything.
        const _agentDialogLinkPayloads = function (raw) {
            const out = [];
            if (raw == null) return out;
            const anchor = /<a\shref=['"](.*?)['"]\s*>(.*?)<\/a>/gi;
            let m;
            while ((m = anchor.exec(String(raw))) !== null && out.length < 12) {
                const parts = String(m[1]).split(',');
                let kind = parts[0];
                if (kind === 'startquest') {
                    out.push({kind: kind, quest_id: Number(parts[1])});
                } else if (kind === 'validateobjective') {
                    out.push({kind: kind, quest_id: Number(parts[1]),
                              objective_id: Number(parts[2])});
                } else if (kind === 'map') {
                    out.push({kind: kind, world_x: ~~parts[1], world_y: ~~parts[2]});
                } else {
                    out.push({kind: 'other', href: String(m[1]).slice(0, 60)});
                }
            }
            return out;
        };
        const _agentDialogLinks = function (info) {
            const links = [];
            const collect = function (raw, from, index) {
                const found = _agentDialogLinkPayloads(raw);
                for (let k = 0; k < found.length; k++) {
                    found[k].from = from;
                    if (index != null) found[k].reply_index = index;
                    links.push(found[k]);
                }
            };
            collect(info.raw_msg, 'message', null);
            const texts = info.texts || [];
            for (let i = 0; i < texts.length && i < 12; i++) collect(texts[i], 'reply', i);
            return links;
        };
        const _agentStartQuestOffered = function (links) {
            for (let i = 0; i < links.length; i++) {
                let q = links[i].quest_id;
                if (links[i].kind === 'startquest' && typeof q === 'number'
                        && !isNaN(q) && q > 0) return q;
            }
            return null;
        };
        // Which live object owns the client's own link handler. Calling `_linkHandler` is the
        // faithful way to accept (it sends the message AND closes the dialog, exactly as a click
        // does); `dofus.sendMessage` is the fallback. Detection is published instead of assumed,
        // because wiring a verb to a method this build does not expose is the mistake G2 was held
        // back for.
        const _agentLinkHandlerOwner = function (info) {
            if (info.ui && typeof info.ui._linkHandler === 'function') return 'gui.npcDialogUi';
            if (info.handler && typeof info.handler._linkHandler === 'function') {
                return 'gui.npcDialogHandler';
            }
            return null;
        };
        // Whether this client knows the quest at all (active or finished). A start-shaped
        // `quest.advance {quest_id}` inside a dialog is refused only for a quest the client
        // has never accepted, because that shape was the start request's (G33); a known
        // quest keeps the reply-0 behaviour the tutorial relies on.
        const _agentQuestKnown = function (questId) {
            const q = window.gui && window.gui.playerData && window.gui.playerData.quests
                && window.gui.playerData.quests.standardQuests;
            if (!q) return false;
            try {
                return !!((typeof q.isActiveQuestById === 'function'
                            && q.isActiveQuestById(questId))
                    || (typeof q.isFinishedQuestById === 'function'
                            && q.isFinishedQuestById(questId)));
            } catch (e) { return false; }
        };
        const _agentDialogState = function () {
            const info = _agentDialogInfo();
            const dialogKey = info.in_dialog
                ? String(info.npc_id) + '|' + String(info.message)
                    + '|' + ((info.ids && info.ids.length) ? info.ids.join(',') : '')
                : 'closed';
            if (dialogKey !== _agentDialogKey) {
                _agentDialogKey = dialogKey;
                _agentDialogSeq += 1;
                _agentDialogAt = Date.now();
            }
            if (!info.in_dialog) {
                return { open: false, seq: _agentDialogSeq,
                         age_ms: _agentDialogAt ? Date.now() - _agentDialogAt : null };
            }
            const texts = info.texts || [];
            const ids = info.ids || [];
            const count = Math.max(texts.length, ids.length);
            const replies = [];
            for (let i = 0; i < count && i < 12; i++) {
                const rid = ids[i] != null ? Number(ids[i]) : null;
                replies.push({
                    index: i,
                    text: texts[i] != null ? _agentPlainText(texts[i]) : null,
                    reply_id: rid != null && !isNaN(rid) ? rid : (ids[i] != null ? ids[i] : null)
                });
            }
            const links = _agentDialogLinks(info);
            return {
                open: true,
                seq: _agentDialogSeq,
                age_ms: _agentDialogAt ? Date.now() - _agentDialogAt : null,
                npc_id: info.npc_id,
                name_id: info.name_id,
                message: info.message,
                replies: replies,
                reply_count: count,
                ids_ready: !!(info.ids && info.ids.length),
                ids_present: info.ids != null,
                text_ready: !!texts.length,
                links: links,
                start_quest: _agentStartQuestOffered(links),
                link_handler: _agentLinkHandlerOwner(info)
            };
        };

        // Structured UI state for the brain: open windows/popups, the open
        // dialog (question + reply options), and the overlay. Every read here
        // is of live client structures; when a structure is not enumerable the
        // field is null/empty rather than invented. `window.__uiState()`
        // exposes the same shape, and `_agentSnapshot()` rides these reads to
        // the brain through the `state.snapshot` ack the host already makes --
        // no extra wire traffic.
        const _agentWindowDom = function (win) {
            if (!win) return null;
            // The client's window objects do not publish a DOM handle on a
            // documented field, so a few plausible ones are tried; absence
            // simply disables the DOM scan for that window.
            const keys = ['rootElement', '_container', 'container', '_dom', '_element', 'element', '_root'];
            for (let i = 0; i < keys.length; i++) {
                const el = win[keys[i]];
                if (el && typeof el.querySelectorAll === 'function') return el;
            }
            return null;
        };
        const _agentWindowTitle = function (win, dom) {
            let t = win ? (win.title || win.titleText || win.name) : null;
            if (t == null && dom) {
                try {
                    const h = dom.querySelector('.titleBar, [class*="title"] h1, [class*="title"] h2');
                    if (h && h.textContent) t = _agentPlainText(h.textContent);
                } catch (e) {}
            }
            return (t != null && t !== '') ? String(t).slice(0, 80) : null;
        };
        const _agentWindowCloseButton = function (win, dom) {
            if (win && typeof win.canClose !== 'undefined') return !!win.canClose;
            if (!dom) return null;
            try {
                return !!dom.querySelector('[class*="close"], [aria-label*="close" i]');
            } catch (e) { return null; }
        };
        const _agentWindowButtons = function (win, dom) {
            // Action buttons as the client renders them, excluding the close
            // button; a label is only as good as the button's text content.
            const out = [];
            if (win && Array.isArray(win.buttons)) {
                for (let i = 0; i < win.buttons.length && i < 16; i++) {
                    const b = win.buttons[i];
                    const label = (b && b.label != null) ? b.label : b;
                    out.push({ label: label != null ? String(label).slice(0, 60) : null,
                               class: null });
                }
                return out;
            }
            if (!dom) return out;
            try {
                // wui buttons are divs carrying a Button class, not <button>
                // elements; the tag scan found none of them (measured: every
                // window reported zero buttons). Visible [class*=Button]
                // nodes only, own text only, close chrome excluded.
                const els = dom.querySelectorAll('[class*=Button]');
                for (let i = 0; i < els.length && out.length < 16; i++) {
                    const el = els[i];
                    const cls = String(el.className || '');
                    if (/close/i.test(cls)) continue;
                    const r = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
                    if (!r || !r.width || !r.height) continue;
                    let txt = '';
                    for (let c = 0; c < el.childNodes.length; c++) {
                        if (el.childNodes[c].nodeType === 3) txt += el.childNodes[c].nodeValue;
                    }
                    txt = _agentPlainText(txt);
                    if (!txt) txt = _agentPlainText(el.textContent);
                    out.push({ label: txt ? txt.slice(0, 60) : null,
                               class: cls.slice(0, 60) || null });
                }
            } catch (e) {}
            return out;
        };
        const _agentWindowInputs = function (dom) {
            // Form controls inside a window (quantities, search fields): what
            // a ui.tap would press is useless without knowing a field exists
            // and what it holds. Password-typed values are never carried.
            const out = [];
            if (!dom) return out;
            try {
                const els = dom.querySelectorAll('input, select, textarea');
                for (let i = 0; i < els.length && out.length < 8; i++) {
                    const el = els[i];
                    const r = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
                    if (!r || !r.width || !r.height) continue;
                    const typ = String(el.type || el.tagName || '').toLowerCase();
                    out.push({
                        tag: String(el.tagName || '').toLowerCase(),
                        type: typ || null,
                        name: String(el.name || el.id || '').slice(0, 40) || null,
                        value: typ === 'password' ? null
                            : String(el.value != null ? el.value : '').slice(0, 40)
                    });
                }
            } catch (e) {}
            return out;
        };
        const _agentWindowFocused = function (win, mgr, name, dom) {
            try {
                if (win && typeof win.focused !== 'undefined') return !!win.focused;
                if (mgr && typeof mgr.getLastFocusedWindowId === 'function') {
                    // The manager's own answer (measured live: the method exists
                    // on this build's managers; the field guesses below read
                    // undefined and left every window focused:null).
                    const fid = mgr.getLastFocusedWindowId();
                    if (fid != null) {
                        const plain = String(name).split(' > ')[0].trim();
                        return fid === plain || fid === name;
                    }
                }
                if (mgr) {
                    const f = (mgr.focusedWindow !== undefined) ? mgr.focusedWindow
                        : (mgr._focusedWindow !== undefined) ? mgr._focusedWindow
                        : (mgr.activeWindow !== undefined) ? mgr.activeWindow : null;
                    if (f !== null && f !== undefined) return f === name || f === win;
                }
                if (dom && document.activeElement && dom.contains(document.activeElement)) return true;
            } catch (e) {}
            return null;
        };
        const _agentUIWindows = function () {
            const out = [];
            let names = null;
            try { names = _agentOpenWindows(); } catch (eN) { names = null; }
            if (!Array.isArray(names)) return out;   // no enumerable window manager
            const mgr = _agentWindowManager();
            for (let i = 0; i < names.length && i < 24; i++) {
                const name = names[i];
                let win = null;
                try {
                    // getOpenWindows reports display paths ("grimoire > spells");
                    // getWindow keys are the plain ids ("grimoire") -- the same
                    // split _agentCloseWindow does, missing here meant every
                    // tabbed window vanished from the structured list.
                    const plainName = String(name).split(' > ')[0].trim();
                    win = mgr && typeof mgr.getWindow === 'function'
                        ? mgr.getWindow(plainName) : null;
                } catch (eW) { win = null; }
                if (!win || !win.openState) continue;  // closed between listing and read
                const dom = _agentWindowDom(win);
                out.push({
                    type: name,
                    title: _agentWindowTitle(win, dom),
                    close_button: _agentWindowCloseButton(win, dom),
                    buttons: _agentWindowButtons(win, dom),
                    inputs: _agentWindowInputs(dom),
                    focused: _agentWindowFocused(win, mgr, name, dom)
                });
            }
            return out;
        };
        // The overlay has no client API in this build, so scan the game DOM for
        // elements that declare themselves an overlay or a panorama. Honest
        // default: {type: null, visible: false}.
        const _agentUIOverlay = function () {
            let els = null;
            try {
                els = document.documentElement.querySelectorAll(
                    '[class*="overlay"], [class*="panorama"], [id*="overlay"], [id*="panorama"]');
            } catch (e) { els = null; }
            for (let i = 0; els && i < els.length && i < 10; i++) {
                const el = els[i];
                const r = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
                if (!r || !r.width || !r.height) continue;
                const cls = String(el.className || el.id || '');
                return { type: cls.slice(0, 80) || null, visible: true };
            }
            return { type: null, visible: false };
        };
        // Visible button-class controls anywhere in the game DOM, whether or
        // not a window manager owns them: the fight HUD (leaveButton and
        // friends), popups rendered outside the window list, and similar
        // chrome a policy needs to see before it can act. Menu-bar icons are
        // already carried separately (menu_icons) and skipped here.
        const _agentDomControls = function () {
            const out = [];
            try {
                const els = document.documentElement.querySelectorAll('[class*=Button]');
                for (let i = 0; i < els.length && out.length < 24; i++) {
                    const el = els[i];
                    const cls = String(el.className || '');
                    if (cls.indexOf('menuBarIcon') !== -1) continue;
                    const r = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
                    if (!r || !r.width || !r.height) continue;
                    let txt = '';
                    for (let c = 0; c < el.childNodes.length; c++) {
                        if (el.childNodes[c].nodeType === 3) txt += el.childNodes[c].nodeValue;
                    }
                    txt = _agentPlainText(txt);
                    if (!txt) txt = _agentPlainText(el.textContent);
                    out.push({
                        label: txt ? txt.slice(0, 60) : null,
                        class: cls.slice(0, 80) || null,
                        rect: [Math.round(r.left), Math.round(r.top),
                               Math.round(r.width), Math.round(r.height)],
                        disabled: /(?:^|\s)disabled(?:\s|$)/.test(cls)
                    });
                }
            } catch (e) {}
            return out;
        };
        const _agentUIState = function () {
            const windows = _agentUIWindows();
            let d = { open: false };
            try { d = _agentDialogState(); } catch (eD) { d = { open: false }; }
            const replies = d.open ? (d.replies || []) : [];
            const dialog = {
                open: !!d.open,
                question: d.open ? d.message : null,
                options: replies.map(function (r) {
                    return { replyId: r.reply_id, text: r.text != null ? r.text : null };
                }),
                // Every offered option is unanswered while the dialog is open;
                // the client keeps no per-option answered state to read.
                unanswered: replies.length
            };
            const overlay = _agentUIOverlay();
            return { windows: windows, dialog: dialog, overlay: overlay,
                     controls: _agentDomControls() };
        };
        window.__uiState = function () {
            return _agentUIState();
        };

        // Every monster group on the current map, in the shape the client itself
        // reads. The group id is the actor id sent in
        // GameRolePlayAttackMonsterRequestMessage; `staticInfos` carries one
        // main creature plus underlings, each with its own level and boss flags.
        // Only fields the client actually provides are exposed -- a missing level
        // stays null instead of becoming 0, so an estimator can tell "unknown"
        // from "level zero".
        // One group-membership read, shared by the map listing and the group search so the two
        // cannot disagree about which actors a group contains. The served bundle answers this
        // question itself: `actorManager.getActorFromMonsterId` matches `data.creatureGenericId`
        // or `data.staticInfos.mainCreatureLightInfos.creatureGenericId`, and the client's own
        // enumeration is `[mainCreatureLightInfos].concat(underlings)` -- nine sites each.
        // `monsters` is the shape of the monster-group *reference* database, and `fight.join`
        // used to read only that, so a named-monster join could never match on a map the listing
        // showed as full of groups (KNOWN_GAPS G7). `actorList` appears nowhere in the bundle:
        // the manager's collection is `actors`, which its constructor initialises to `{}`.
        const _groupMembers = function (a) {
            const d = (a && a.data) || {};
            const si = d.staticInfos || (a && a.staticInfos) || {};
            let members = [];
            if (si.mainCreatureLightInfos) members.push(si.mainCreatureLightInfos);
            if (Array.isArray(si.underlings)) members = members.concat(si.underlings);
            if (!members.length && d.creatureGenericId != null) {
                members = [{creatureGenericId: d.creatureGenericId, level: d.level}];
            }
            if (!members.length) {
                const legacy = si.monsters || d.monsters || [];
                if (Array.isArray(legacy)) members = legacy;
            }
            return members;
        };
        // One search for "which group on this map contains monster N", shared by `fight.join` and
        // by the named-mob branch of `farm.start`. They used to walk the actors separately, so a
        // focus order could be refused as "not on this map" by the loop that read `monsters`
        // while the listing that read the live shape showed the group standing right there
        // (KNOWN_GAPS G7). `wanted == null` means "any group", which is what a plain fight
        // objective asks for. The scan never stops early: on a refusal, the ids that *were* found
        // are the only way to tell a wrong generic id from an empty membership read.
        // Deliberately wider than the client's own `getActorFromMonsterId`, which only sees the
        // leader: a player is allowed to join a group whose named minion is not its boss, and a
        // goal that arrives as a string still has to match (the client compares with `===`).
        const _findMonsterGroup = function (wanted) {
            const am = window.actorManager
                || (window.isoEngine && window.isoEngine.actorManager) || null;
            const actors = (am && am.actors) || null;
            const out = {manager: !!am, path: am ? (am.actors ? 'actors' : 'none') : 'none',
                group: null, key: null, groups: 0, monsters: []};
            if (!actors) return out;
            for (const k in actors) {
                if (!Object.prototype.hasOwnProperty.call(actors, k)) continue;
                const a = actors[k] || {};
                const ty = (a.data && a.data.type) || a._type || a.type;
                if (ty !== 'GameRolePlayGroupMonsterInformations') continue;
                out.groups += 1;
                if (!out.group && wanted == null) { out.group = a; out.key = k; }
                const members = _groupMembers(a);
                for (let i = 0; i < members.length; i++) {
                    const m = members[i] || {};
                    let mid = m.creatureGenericId != null ? m.creatureGenericId
                        : (m.genericId != null ? m.genericId : m.monsterId);
                    if (mid == null) continue;
                    let idn = Number(mid);
                    if (out.monsters.length < 24 && out.monsters.indexOf(idn) < 0) {
                        out.monsters.push(idn);
                    }
                    if (!out.group && wanted != null && idn === Number(wanted)) {
                        out.group = a;
                        out.key = k;
                    }
                }
            }
            return out;
        };
        const _listMonsterGroups = function () {
            const am = window.actorManager
                || (window.isoEngine && window.isoEngine.actorManager) || null;
            const actors = (am && am.actors) || null;
            const out = [];
            // An empty group list has three very different causes -- no actor collection,
            // a collection whose actors never match the type filter, or a map that really
            // has no group -- and all 4,782 recorded observations returned the same
            // `groups: []`, which is the answer the planner was handed every time it wanted
            // to join a fight. Counting what was iterated makes the next live map say which
            // of the three it was, instead of another guess (KNOWN_GAPS G7).
            const scan = {manager: !!am, path: null, seen: 0, matched: 0, types: {}};
            if (am) {
                scan.path = am.actors ? 'actors' : 'none';
            }
            window.__agentGroupScan = scan;
            if (!actors) return out;
            for (const k in actors) {
                if (!Object.prototype.hasOwnProperty.call(actors, k)) continue;
                const a = actors[k] || {};
                const d = a.data || {};
                let ty = d.type || a._type || a.type;
                scan.seen += 1;
                const tyKey = ty == null ? 'null' : String(ty);
                if (scan.types[tyKey] == null && Object.keys(scan.types).length >= 24) {
                    scan.types.other = (scan.types.other || 0) + 1;
                } else {
                    scan.types[tyKey] = (scan.types[tyKey] || 0) + 1;
                }
                if (ty !== 'GameRolePlayGroupMonsterInformations') continue;
                scan.matched += 1;
                const members = [];
                const addMember = function (m) {
                    if (!m) return;
                    const light = m.staticInfos || m;
                    let id = m.creatureGenericId != null ? m.creatureGenericId
                        : (light.creatureGenericId != null
                            ? light.creatureGenericId : null);
                    if (id == null) return;
                    members.push({
                        monster_id: Number(id),
                        level: light.level != null ? Number(light.level) : null,
                        is_boss: !!light.isBoss,
                        is_mini_boss: !!light.isMiniBoss
                    });
                };
                const rawMembers = _groupMembers(a);
                const si = d.staticInfos || a.staticInfos || {};
                for (let u = 0; u < rawMembers.length; u++) addMember(rawMembers[u]);
                const ids = [];
                let total = 0;
                let known = 0;
                let maxLevel = null;
                let boss = false;
                for (let mi = 0; mi < members.length; mi++) {
                    const mem = members[mi];
                    ids.push(mem.monster_id);
                    if (mem.level != null && !isNaN(mem.level)) {
                        total += mem.level;
                        known += 1;
                        if (maxLevel == null || mem.level > maxLevel) maxLevel = mem.level;
                    }
                    if (mem.is_boss) boss = true;
                }
                const cid = a.actorId != null ? a.actorId
                    : (d.contextualId != null ? d.contextualId
                    : (a.contextualId != null ? a.contextualId
                    : (a.id != null ? a.id : Number(k))));
                const gid = cid != null ? Number(cid) : null;
                out.push({
                    group_id: gid != null && !isNaN(gid) ? gid : null,
                    contextualId: gid != null && !isNaN(gid) ? gid : null,
                    cell: a.cellId != null ? a.cellId
                        : (a.position && a.position.cell),
                    monster_ids: ids,
                    members: members.slice(0, 8),
                    member_count: members.length,
                    levels_known: known,
                    // Null unless every level is known: a partial sum would look
                    // like a weaker group than it is.
                    total_level: (members.length && known === members.length)
                        ? total : null,
                    max_level: maxLevel,
                    is_boss: boss,
                    scale_level: d.scaleLevel != null ? Number(d.scaleLevel) : null,
                    static_keys: Object.keys(si).slice(0, 12)
                });
            }
            return out;
        };

        // The client's own error channel, five messages deep.
        //
        // The served bundle routes TextInformationMessage to
        // `window.gui.chat.logError` when msgType is TEXT_INFORMATION_ERROR and
        // to `logMsg` otherwise. That is where the server's answer to a refused
        // action appears -- an NPC that will not talk, an item it will not
        // place, an objective it will not validate. Wrapping the chat's own
        // method keeps the exact words and the exact moment; nothing in the
        // loop reads it as a decision yet, it only stops a refusal from looking
        // like a no-op. The wrapper calls straight through, and the marker on it
        // keeps a reload from stacking a second copy.
        const _agentClientErrors = [];
        const _agentMakeErrorHook = function (store) {
            return function (chat) {
                if (!chat || typeof chat.logError !== 'function') return false;
                if (chat.logError.__agentHooked) return false;
                const orig = chat.logError;
                const wrapped = function (text) {
                    try {
                        const msg = String(text == null ? '' : text)
                            .replace(/\s+/g, ' ').trim();
                        if (msg) {
                            store.push({ at: Date.now(), text: msg.slice(0, 200) });
                            while (store.length > 5) store.shift();
                        }
                    } catch (e) {}
                    return orig.apply(chat, arguments);
                };
                wrapped.__agentHooked = true;
                // The chat hook below may already have wrapped logError; keep its
                // marker on this wrapper or the next snapshot would stack a
                // second copy of one of the two hooks.
                wrapped.__agentChatHooked = !!orig.__agentChatHooked;
                chat.logError = wrapped;
                return true;
            };
        };
        const _agentHookClientErrors = _agentMakeErrorHook(_agentClientErrors);

        // Inbound chat capture. Only outbound `chat.say` existed, so what other
        // players (and the server) said never reached a snapshot. The bundle
        // routes player chat (`ChatServerMessage` et al.) through
        // `gui.chat._logNewMessage(msg)` with {channel, senderId, senderName,
        // content}, and system text through `logMsg(text, channel)` /
        // `logError(text)` -- the same seam `_agentHookClientErrors` uses -- so
        // all three are tapped into one bounded ring. Wrappers call straight
        // through and carry markers so a snapshot cannot stack a second copy;
        // the logError wrapper propagates `__agentHooked` for the same reason
        // the error hook propagates `__agentChatHooked` above.
        const _agentChatRing = window.__agentChatRing
            || (window.__agentChatRing = []);
        const _agentChatPush = function(channel, sender, text) {
            try {
                const msg = String(text == null ? '' : text)
                    .replace(/\s+/g, ' ').trim();
                if (!msg) return;
                _agentChatRing.push({
                    channel: channel != null ? channel : null,
                    sender: sender != null && sender !== '' ? String(sender) : null,
                    text: msg.slice(0, 500),
                    at: Date.now()
                });
                while (_agentChatRing.length > 200) {
                    _agentChatRing.shift();
                    window.__agentChatDropped = (window.__agentChatDropped || 0) + 1;
                }
            } catch (e) {}
        };
        const _agentHookChat = function(chat) {
            if (!chat) return false;
            let hooked = false;
            try {
                if (typeof chat.logMsg === 'function' && !chat.logMsg.__agentChatHooked) {
                    const origLogMsg = chat.logMsg;
                    const wrappedLogMsg = function(text, channel) {
                        try {
                            _agentChatPush(channel != null ? channel : null, null, text);
                        } catch (e) {}
                        return origLogMsg.apply(chat, arguments);
                    };
                    wrappedLogMsg.__agentChatHooked = true;
                    chat.logMsg = wrappedLogMsg;
                    hooked = true;
                }
                if (typeof chat.logError === 'function' && !chat.logError.__agentChatHooked) {
                    const origLogError = chat.logError;
                    const wrappedLogError = function(text) {
                        try { _agentChatPush('error', null, text); } catch (e) {}
                        return origLogError.apply(chat, arguments);
                    };
                    wrappedLogError.__agentChatHooked = true;
                    wrappedLogError.__agentHooked = !!origLogError.__agentHooked;
                    chat.logError = wrappedLogError;
                    hooked = true;
                }
                if (typeof chat._logNewMessage === 'function'
                        && !chat._logNewMessage.__agentChatHooked) {
                    const origNewMessage = chat._logNewMessage;
                    const wrappedNewMessage = function(msg) {
                        try {
                            if (msg && typeof msg === 'object') {
                                _agentChatPush(
                                    msg.channel != null ? msg.channel : null,
                                    msg.senderName != null ? msg.senderName
                                        : (msg.senderId != null ? msg.senderId
                                            : msg.sender),
                                    msg.content != null ? msg.content : msg.text);
                            }
                        } catch (e) {}
                        return origNewMessage.apply(chat, arguments);
                    };
                    wrappedNewMessage.__agentChatHooked = true;
                    chat._logNewMessage = wrappedNewMessage;
                    hooked = true;
                }
            } catch (e) {}
            return hooked;
        };

        // What the tutorial currently allows.
        //
        // While a tutorial step is running the client disables map crossings and
        // restricts taps to one NPC or a set of cells. `gotoNeighbourMap` bypasses
        // that gate and asks the server for a transition the tutorial is about to
        // refuse: a live session walked to the edge cell and then sat there while
        // the agent re-sent the same request. The scenario step is the authority on
        // what may happen next, so expose it instead of guessing from the map.
        const _agentTutorial = function () {
            const sm = (window.gui && window.gui.scenarioManager) || null;
            if (!sm) return null;
            const iso = window.isoEngine || null;
            const dirs = ['left', 'right', 'top', 'bottom'];
            const can = {};
            for (let i = 0; i < dirs.length; i++) {
                const d = dirs[i];
                let blocked = false;
                try {
                    blocked = !!(typeof sm.isBehaviourEnabled === 'function'
                        && sm.isBehaviourEnabled('DISABLE_' + d.toUpperCase()
                            + '_SLIDE_CHANGEMAP'));
                } catch (e) {}
                can[d] = !blocked;
            }
            let cells = null;
            try {
                let raw = iso && iso.unblockedCells;
                if (raw && typeof raw === 'object') {
                    // An empty gate is not "no gate": a step that calls
                    // setUnblockedCells({}) forbids every cell, which is how a talk
                    // step pins the character in place. Only a null gate means
                    // "all cells allowed".
                    cells = [];
                    for (const k in raw) {
                        if (Object.prototype.hasOwnProperty.call(raw, k) && raw[k]) {
                            const n = Number(k);
                            if (isFinite(n)) cells.push(n);
                        }
                    }
                    cells.sort(function (a, b) { return a - b; });
                }
            } catch (e) { cells = null; }
            let npc = null;
            try {
                const ni = iso && iso.unblockedNpcId;
                // -1 means no NPC restriction; 0 is a real restriction to "no NPC",
                // and collapsing it to null would tell the planner every tap is open.
                if (ni != null && Number(ni) !== -1) npc = Number(ni);
            } catch (e) {}
            const questId = Number(sm.currentQuestId);
            const stepId = Number(sm.currentStepId);
            const specialId = Number(sm.currentSpecialStepId);
            // What the current step itself asks the player to press. A scenario
            // step's executeStart calls a hint helper by name (`pointToChallenge`,
            // `pointToConfirmUpgradeSpell`); those controls have no stable CSS
            // class, so the page resolves them by object path in ui.tap. The
            // checkpoint and the numeric behaviour list are published as data so
            // the planner can tell two steps apart even when both are sub-steps.
            let checkpoint = null, behaviours = null, hint = null, wantsTap = false;
            let endNames = null;
            let menuHint = null, openWindow = null, interactiveHint = null;
            // Every later tutorial points at its control the same way the first one
            // does: an executeStart call to a hint helper. The helper name is the
            // control's identity; a numeric argument is the row it wants. The page
            // resolves each name by the same object path the helper itself walks
            // (see _agentClientTarget); `close:NAME` is a window close, not a tap.
            const HINTS = [
                ['pointToChallenge', 'challenge', null],
                ['pointToConfirmUpgradeSpell', 'spell_upgrade_confirm', null],
                ['displayHighlightedSpellButtons', 'spell_plus', null],
                ['characUpdate', 'charac_update', null],
                [/pointToInteractiveNPCContextualMenuAction\((\d+)/, 'npc_menu', 'index'],
                [/pointToInteractiveContextualMenuAction\((\d+)/, 'contextual_menu', 'index'],
                [/pointToFirstDropBestiaryMonsterWithSpecificDrop/, 'bestiary_drop', null],
                [/pointToFirstNormalBestiaryMonsterWithSpecificDrop/, 'bestiary_monster', null],
                [/pointToFirstTradeNPCInventorySlot/, 'trade_slot', null],
                [/pointToNPCTradeValidateBtn/, 'trade_validate', null],
                [/pointToFirstCraftItemSlot/, 'craft_slot', null],
                [/dragDropItemSlotToCraftActorBox/, 'craft_drag', null],
                [/pointToRecipeBtn/, 'craft_recipe', null],
                [/pointToMergeBtn/, 'craft_merge', null],
                [/pointToShopCategory\((\d+)/, 'shop_category', 'index'],
                [/pointToShopItem\((\d+)/, 'shop_item', 'index'],
                [/pointToInfoBtnSellShop/, 'sell_info', null],
                [/pointToWindowCloseButton\(["']([A-Za-z]+)["']\)/, 'close', 'name'],
            ];
            try {
                const step = sm.currentStep || null;
                if (step) {
                    const cp = Number(step.questStepCheckpoint);
                    if (isFinite(cp)) checkpoint = cp;
                    const beh = step.behaviours;
                    if (Object.prototype.toString.call(beh) === '[object Array]') {
                        behaviours = [];
                        for (let bi = 0; bi < beh.length; bi++) {
                            const bn = Number(beh[bi]);
                            if (isFinite(bn)) behaviours.push(bn);
                        }
                    }
                    let startSrc = '';
                    try { startSrc = String(step.executeStart || ''); } catch (eSrc) {}
                    let endSrc = '';
                    try { endSrc = String(step.endingCondition || ''); } catch (eEnd) {}
                    wantsTap = endSrc.indexOf('TAP_ANYWHERE') !== -1;
                    // What the step's own condition names, as data: a step that ends on
                    // FIGHTER_TURN is waiting for a fight to begin, one that ends on
                    // CHANGE_MAP is waiting for a crossing. Live 2026-10-29 the loop
                    // re-asked crossings for a FIGHTER_TURN step on a map with no
                    // monster group; the name was in this source the whole time.
                    endNames = [];
                    const erx = /conditionTypeEnum\.([A-Z_]+)/g;
                    let em;
                    while ((em = erx.exec(endSrc)) !== null) {
                        if (endNames.indexOf(em[1]) === -1) endNames.push(em[1]);
                    }
                    const mm = startSrc.match(/pointToMenuIcon\(["']([A-Za-z]+)["']\)/);
                    if (mm) menuHint = mm[1];
                    // A step that ends on WINDOW_OPENED names the window it is
                    // waiting for (`WINDOW_OPENED && "characUpdate" === t.windowId`).
                    // The planner presses whatever control opens that window.
                    const mo = endSrc.match(/WINDOW_OPENED[^;?]{0,100}?["']([A-Za-z]+)["']\s*===\s*t\.windowId/);
                    if (mo) openWindow = mo[1];
                    // The map element a step highlights (playInteractiveElementTap)
                    // is tapped through isoEngine.useInteractive by element id.
                    const ih = startSrc.match(/playInteractiveElementTap\((\d+)/);
                    if (ih) interactiveHint = Number(ih[1]);
                    for (let hi = 0; hi < HINTS.length && !hint; hi++) {
                        let pat = HINTS[hi][0];
                        const hname = HINTS[hi][1];
                        let hkind = HINTS[hi][2];
                        if (typeof pat === 'string') {
                            if (startSrc.indexOf(pat) !== -1) hint = hname;
                            continue;
                        }
                        const hmt = startSrc.match(pat);
                        if (!hmt) continue;
                        hint = hkind === 'index' ? hname + ':' + (hmt[1] || '0')
                            : hkind === 'name' ? hname + ':' + hmt[1]
                            : hname;
                    }
                }
            } catch (eStep) {}
            return {
                active: !!(sm.currentStep || specialId >= 0),
                quest_id: questId > 0 ? questId : null,
                step_id: stepId >= 0 ? stepId : null,
                special_step_id: specialId >= 0 ? specialId : null,
                step_checkpoint: checkpoint,
                hint_target: hint,
                interactive_hint: interactiveHint,
                menu_hint: menuHint,
                open_window: openWindow,
                tap_anywhere: wantsTap,
                ending_conditions: endNames,
                behaviour_ids: behaviours,
                can_change_map: can,
                unblocked_cells: cells,
                unblocked_npc_id: npc
            };
        };

        // What the client knows about this map, in the shape a decision needs.
        //
        // Navigation only ever asked for a destination map id. A quest can ask for a
        // specific spot instead ("click the right edge"), and an agent cannot act on
        // that from a map id alone. This is the observation side of that contract:
        // the exits and their border cells, the NPCs here, and the interactive
        // elements here. It is deliberately generic -- no quest ids, no hard-coded
        // targets -- so a policy can decide from the details for any objective.
        // A house door is a cell, not a border flag.
        //
        // Live 2026-10-29 on map 146276352: the map publishes no change-map cell,
        // no door element and no interactive, yet walking onto cell 451 moved the
        // party to 145490435, and walking onto 346 outside moved it back. The mark
        // is painted into the map, so the only source of truth is a transition that
        // actually happened -- the server performs it when the cell is stepped on.
        // Every change (ours or a human's) records (from_map, cell) -> to_map in
        // localStorage, so the second visit to that map needs no discovery. This is
        // what makes entering and leaving a house repeatable instead of a one-off.
        const _DOOR_STORE = 'dofusFarm.doorCells';
        const _KNOWN_DOORS = {
            '145490435': { '146276352': 346 },
            '146276352': { '145490435': 451 }
        };
        let _agentDoorMap = null;
        const _agentDoorLoad = function() {
            if (_agentDoorMap) return _agentDoorMap;
            _agentDoorMap = {};
            try {
                const raw = window.localStorage && window.localStorage.getItem(_DOOR_STORE);
                let obj = raw ? JSON.parse(raw) : null;
                if (obj && typeof obj === 'object') _agentDoorMap = obj;
            } catch (e) {}
            return _agentDoorMap;
        };
        const _agentDoorSave = function() {
            try {
                const keys = Object.keys(_agentDoorMap || {});
                while (keys.length > 400) {
                    delete _agentDoorMap[keys.shift()];
                }
                window.localStorage
                    && window.localStorage.setItem(_DOOR_STORE, JSON.stringify(_agentDoorMap));
            } catch (e) {}
        };
        const _agentDoorNote = function(fromMap, cell, toMap, how) {
            if (fromMap == null || cell == null || toMap == null) return;
            if (Number(fromMap) === Number(toMap)) return;
            // Map id 0 is "the client is between maps" (login, transition, fallout),
            // not a destination: recording it taught a door to nowhere (2026-10-29).
            if (!(Number(fromMap) > 0) || !(Number(toMap) > 0)
                    || !isFinite(Number(cell))) return;
            const store = _agentDoorLoad();
            const bucket = store[String(fromMap)] || (store[String(fromMap)] = {});
            const prior = bucket[String(cell)];
            // A walked transition outranks an inferred one: the cell is known to
            // work, so an arrival guess must not replace it.
            if (prior && prior.via !== 'arrival' && how === 'arrival') return;
            bucket[String(cell)] = { to: Number(toMap), at: Date.now(),
                                     via: how || 'walk' };
            _agentDoorSave();
        };
        const _agentDoorForget = function(mapId, cell) {
            const store = _agentDoorLoad();
            const bucket = store[String(mapId)];
            if (!bucket || bucket[String(cell)] == null) return;
            delete bucket[String(cell)];
            _agentDoorSave();
        };
        const _agentDoorList = function(mapId) {
            const store = _agentDoorLoad();
            const bucket = store[String(mapId)] || {};
            const out = [];
            const seen = {};
            for (const k in bucket) {
                if (!Object.prototype.hasOwnProperty.call(bucket, k)) continue;
                const v = bucket[k] || {};
                const toMap = v.to != null ? Number(v.to) : null;
                if (toMap != null) seen[toMap] = true;
                out.push({ cell: Number(k), to_map: toMap,
                           at: v.at || null, via: v.via || 'walk' });
            }
            const known = _KNOWN_DOORS[String(mapId)];
            if (known) {
                for (const to in known) {
                    if (!Object.prototype.hasOwnProperty.call(known, to)) continue;
                    const toNum = Number(to);
                    if (!seen[toNum]) {
                        out.push({ cell: Number(known[to]), to_map: toNum,
                                   at: null, via: 'known' });
                    }
                }
            }
            return out;
        };
        const _agentDoorFor = function(mapId, toMap) {
            const list = _agentDoorList(mapId);
            let inferred = null;
            let known = null;
            for (let i = 0; i < list.length; i++) {
                if (Number(list[i].to_map) !== Number(toMap)) continue;
                if (list[i].via === 'walk') return list[i].cell;
                if (list[i].via === 'known') {
                    if (known == null) known = list[i].cell;
                } else {
                    if (inferred == null) inferred = list[i].cell;
                }
            }
            if (inferred != null) return inferred;
            if (known != null) return known;
            return null;
        };
        // A transition fires on the movement that *ends* on a border or door cell,
        // not on the cell itself: a character already standing there has nothing
        // to finish, so the client sends nothing. Stepping off first gives it a
        // move to complete. Neighbours are the client's own cell layout (14 per
        // row), checked with the renderer's walkability; `avoid` keeps the caller
        // off cells that mean something else (another map's border).
        // One GameMapMovementRequestMessage may be outstanding at a time: the
        // client sets isMovementWaitingForConfirmation when it sends one, and
        // the server answers a second request made before the first confirms
        // with GameMapNoMovementMessage, which cancels the walk locally.
        // Measured live: a border step-off issued during the previous walk's
        // animation lost both movements and the crossing with them.
        // cancelMoveAndDo is the client's own gate (its tap handler uses it):
        // idle it runs the callback synchronously, busy it defers to settle.
        // Returns 'issued', 'deferred' (will issue on settle), 'no_path'
        // (synchronous refusal, nothing sent) or 'unavailable'.
        const _agentWalkCell = function(cell, adjacent, cb) {
            const iso = window.isoEngine || null;
            if (!iso || typeof iso._movePlayerOnMap !== 'function') {
                return 'unavailable';
            }
            let state = 'issued';
            const issue = function() {
                let r = null;
                try { r = iso._movePlayerOnMap(cell, adjacent, cb); }
                catch (eWalk) { state = 'no_path'; return; }
                if (r == null) state = 'no_path';
            };
            if (typeof iso.cancelMoveAndDo === 'function') {
                let ran = false;
                iso.cancelMoveAndDo(function() { ran = true; issue(); });
                return ran ? state : 'deferred';
            }
            issue();
            return state;
        };

        const _agentStepOffCell = function(cell, avoid) {
            if (cell == null) return null;
            const mr = (window.isoEngine && window.isoEngine.mapRenderer) || null;
            const around = [Number(cell) - 1, Number(cell) + 1,
                          Number(cell) - 14, Number(cell) - 15,
                          Number(cell) - 13, Number(cell) + 13,
                          Number(cell) + 14, Number(cell) + 15];
            for (let i = 0; i < around.length; i++) {
                const cand = around[i];
                if (avoid && avoid.indexOf(cand) >= 0) continue;
                let walkable = false;
                try {
                    walkable = !!(mr && typeof mr.isWalkable === 'function'
                        && mr.isWalkable(cand));
                } catch (eWalk) {}
                if (walkable) return cand;
            }
            return null;
        };
        // Walk to a free cell beside `targetCell` and call `onArrive` when the client
        // confirms the move. Returns the cell walked to, or null if every neighbour was
        // refused.
        //
        // This exists because the client's own "walk next to this cell" form
        // (`_movePlayerOnMap(cell, true, cb)`) fails on maps where it should not: live
        // 2026-11-11 on map 145752833 it answered `_movePlayerOnMap noPath:176:147` for
        // an NPC two cells away, twelve times in one run, and the agent had no second
        // move to make. Its pathfinder is a weighted A* over the whole grid and the
        // adjacency shortcut only fires under conditions we cannot see from outside.
        // Walking to a *free* cell is the form that is verified to work (the door walks
        // have used it since 2026-10-29), so the fallback is to do that ourselves:
        // enumerate the target's neighbours, keep the walkable ones, nearest first.
        //
        // The failure callback fires synchronously with an error and the success
        // callback fires later on the server's confirmation, so a candidate that is
        // rejected does nothing and the loop simply tries the next one.
        const _agentWalkBeside = function(targetCell, onArrive) {
            const iso3 = window.isoEngine;
            const report = { at: Date.now(), target: targetCell, tried: [], ok: null };
            window.__agentWalkBeside = report;
            if (targetCell == null || !iso3
                    || typeof iso3._movePlayerOnMap !== 'function') {
                return null;
            }
            const mr = (iso3.mapRenderer) || null;
            let mine = null;
            try {
                const ua3 = iso3.actorManager && iso3.actorManager.userActor;
                mine = ua3 && ua3.cellId != null ? Number(ua3.cellId) : null;
            } catch (eMine) {}
            const around = [Number(targetCell) - 1, Number(targetCell) + 1,
                          Number(targetCell) - 14, Number(targetCell) - 15,
                          Number(targetCell) - 13, Number(targetCell) + 13,
                          Number(targetCell) + 14, Number(targetCell) + 15];
            const cands = [];
            for (let i = 0; i < around.length; i++) {
                let cand = around[i];
                if (cand == null || cand <= 0 || isNaN(cand)) continue;
                let walkable = false;
                try {
                    walkable = !!(mr && typeof mr.isWalkable === 'function'
                        && mr.isWalkable(cand));
                } catch (eWalk2) {}
                if (walkable) cands.push(cand);
            }
            // Nearest first: index distance is a rough proxy for map distance, and a
            // neighbour on the far side of a wall costs a walk across the map.
            if (mine != null) {
                cands.sort(function (a, b) {
                    return Math.abs(a - mine) - Math.abs(b - mine);
                });
            }
            report.candidates = cands.slice(0);
            for (let j = 0; j < cands.length; j++) {
                const chosen = cands[j];
                let movedState = 'unavailable';
                try {
                    // The cell is bound per candidate rather than read from the loop
                    // variable: the success callback fires on the server's confirmation,
                    // after this function has returned. The early return below keeps
                    // `chosen` correct today, but that is a property of the return, not of
                    // the callback, and arriving on the wrong cell is a silent wrong walk.
                    movedState = _agentWalkCell(chosen, false,
                        (function (walked) {
                            return function (err) {
                                if (err) return;      // rejected: the loop moves on
                                if (typeof onArrive === 'function') {
                                    try { onArrive(walked); } catch (eArrive) {}
                                }
                            };
                        })(chosen));
                } catch (eCand) {
                    movedState = 'no_path';
                }
                if (movedState === 'issued' || movedState === 'deferred') {
                    report.ok = chosen;
                    return chosen;
                }
                report.tried.push(chosen);
            }
            report.ok = false;
            return null;
        };
        // Which border cell was tried last, per "<map>:<direction>". An exit built
        // from geometry lists every walkable cell on that edge, and only one of them
        // is the crossing the server accepts; without advancing past a cell that was
        // reached and did not transition, the caller repeated it forever.
        const _agentEdgeTry = {};
        // The sampler sees the map change but not which of the last cells was the
        // door, so our own walks leave a hint: a nav to a cell that is followed by
        // a change within a few seconds is that cell. A human's walk lands on the
        // star and stops there, which the sampler catches on its own.
        let _agentDoorHint = null;
        const _agentDoorWatch = { map: null, cell: null };
        const _agentDoorTick = function() {
            try {
                const pd = window.gui && window.gui.playerData;
                const pos = pd && pd.position;
                const iso = window.isoEngine || null;
                const ua = iso && iso.actorManager && iso.actorManager.userActor;
                // The live cell lives on the user actor (`cellId`); `position.cell`
                // is not populated in this build and reading it recorded nothing.
                let cell = ua && ua.cellId != null ? Number(ua.cellId)
                    : (pos && pos.cell != null ? Number(pos.cell) : null);
                let mapId = pos && pos.mapId != null ? Number(pos.mapId)
                    : (iso && iso.mapRenderer && iso.mapRenderer.map
                        && iso.mapRenderer.map.id != null
                        ? Number(iso.mapRenderer.map.id) : null);
                if (mapId == null || !(mapId > 0)) return;
                if (_agentDoorWatch.map != null && mapId !== _agentDoorWatch.map) {
                    let from = _agentDoorWatch.cell;
                    const hint = _agentDoorHint;
                    if (hint && Number(hint.map) === Number(_agentDoorWatch.map)
                            && Date.now() - hint.at < 6000) {
                        from = hint.cell;
                    }
                    if (from != null) _agentDoorNote(_agentDoorWatch.map, from, mapId, 'walk');
                    // A transition lands the party on the door cell of the map it
                    // entered, so the landing cell is that map's way back -- known
                    // before anyone has walked out of it. Without this, a house
                    // entered once had no exit in the store and a live session sat
                    // at map 146276352 repeating "map 145490435 is not adjacent"
                    // (29 refusals, 2026-10-29). It is a guess, so it is tagged
                    // `arrival` and dropped if walking it never transitions.
                    if (cell != null) _agentDoorNote(mapId, cell, _agentDoorWatch.map, 'arrival');
                    _agentDoorHint = null;
                } else if (_agentDoorHint) {
                    const stale = Date.now() - _agentDoorHint.at;
                    if (stale > 6000) {
                        const list = _agentDoorList(_agentDoorHint.map);
                        if (Number(_agentDoorHint.map) === Number(mapId)) {
                            for (let d = 0; d < list.length; d++) {
                                if (Number(list[d].cell) === Number(_agentDoorHint.cell)
                                        && list[d].via === 'arrival') {
                                    _agentDoorForget(_agentDoorHint.map, list[d].cell);
                                    break;
                                }
                            }
                        }
                        _agentDoorHint = null;
                    }
                }
                _agentDoorWatch.map = mapId;
                _agentDoorWatch.cell = cell;
            } catch (e) {}
        };
        try {
            if (typeof window.__agentRegisterPeriodicTick === 'function') {
                window.__agentRegisterPeriodicTick(_agentDoorTick);
            } else {
                window.setInterval(_agentDoorTick, 500);
            }
        } catch (e) {}

        // A build that publishes no change-map flags still has borders, and the
        // border is geometry. The client's own `getChangeMapFlags` tests the `c` flag
        // only *after* a cell has passed a purely positional test (left: `i % 14 ==
        // 0`, right: `i % 14 == 13`, top: `i <= 28`, bottom: `i >= 532`), so the set
        // of cells that could carry an exit flag is known without the flags.
        // Measured live 2026-11-10 on map 146540544: every cell was `{l: 66}` or
        // `{l: 67}` -- walkability present, `c` absent -- so `getChangeMapFlags`
        // answered false for all 560 cells, `exits` came back empty, and every
        // crossing fell through to a ChangeMapMessage sent from an interior cell,
        // which the server refuses. The session sent 958 of those for 128 map
        // changes, most of them reconnects: "nowhere to go" was literal.
        const _agentBorderCells = function (dir, cells, isWalkable) {
            const out = [];
            if (!cells || !cells.length) return out;
            const width = 14;              // the client's MAP_WIDTH
            const total = cells.length;    // 560 for every map in this build
            for (let i = 0; i < total; i++) {
                let on = false;
                if (dir === 'left') on = (i % width) === 0;
                else if (dir === 'right') on = (i % width) === width - 1;
                else if (dir === 'top') on = i <= 2 * width;
                else if (dir === 'bottom') on = i >= total - 2 * width;
                if (!on) continue;
                // A border cell nobody can stand on is not an exit. The renderer's
                // own `isWalkable` reads bit 0 of `l` out of fight mode, which is
                // the same test; prefer it so an obstacle update is respected.
                let ok = false;
                if (typeof isWalkable === 'function') {
                    try { ok = !!isWalkable(i); } catch (eW) { ok = false; }
                } else {
                    const c = cells[i];
                    ok = !!(c && (Number(c.l) & 1));
                }
                if (ok) out.push(i);
            }
            return out;
        };

        // The connection manager emits every protocol message twice: once as the
        // raw 'data' envelope carrying _messageType and once under the message's
        // own name. Logging both halved the ring's reach (20 snapshot rows held
        // 10 real messages, measured live). Drop a 'data' row only when the
        // named emit of the same message follows it immediately, so a
        // message with no named listener is still recorded.
        const _agentIncomingDeduped = function () {
            const ring = window.__agentIncomingRing || [];
            const out = [];
            for (let ri = 0; ri < ring.length; ri++) {
                const row = ring[ri];
                const nxt = ring[ri + 1];
                if (row.name === 'data' && row.messageType && nxt
                        && nxt.name === row.messageType
                        && nxt.messageType === row.messageType) {
                    continue;
                }
                out.push(row);
            }
            return out.slice(-20);
        };

        const _agentMapDetails = function () {
            const iso = window.isoEngine || null;
            const pd = (window.gui && window.gui.playerData) || null;
            const pos = (pd && pd.position) || {};
            const coords = pos.coordinates || {};
            let mapId = pos.mapId != null ? pos.mapId
                : (iso && iso.mapData && iso.mapData.mapId != null
                    ? iso.mapData.mapId : null);
            let playerCell = null;
            try {
                const ua = iso && iso.actorManager && iso.actorManager.userActor;
                if (ua) {
                    playerCell = ua.cellId != null ? ua.cellId
                        : (ua.position && ua.position.cell != null
                            ? ua.position.cell : null);
                }
            } catch (e) {}
            const mr = iso && iso.mapRenderer;
            const map = (mr && mr.map) || (iso && iso.mapData) || {};
            if (mapId == null) {
                // `isoEngine.mapData.mapId` is absent on this build (see the
                // NPC reader above); the renderer keys its map by `id`
                // (`setMap`: `this.mapId = i.id` in the bundle).
                try {
                    if (iso && iso.mapData && iso.mapData.id != null) mapId = iso.mapData.id;
                    else if (mr && mr.map && mr.map.id != null) mapId = mr.map.id;
                } catch (eMid) {}
            }
            const dirs = ['left', 'right', 'top', 'bottom'];
            const keys = { left: 'leftNeighbourId', right: 'rightNeighbourId',
                         top: 'topNeighbourId', bottom: 'bottomNeighbourId' };
            // Live page sources for neighbour ids when the picked map object
            // carries none. Measured live 2026-12-16 (R4-stuck): map
            // 150736385 reported neighbours {} and exits [] while manual edge
            // walks crossed fine, because `_agentMapDetails` read fields only
            // from the one picked object. `isoEngine.mapData` (the object
            // `mapRenderer.setMap` installs as `mapRenderer.map`) and the
            // fight manager's own map copy are the same live page's other
            // holders; each is consulted only for a field the picked object
            // lacks. Nothing here invents an id: a field on no live object
            // stays missing, and the exit then falls back to the client's
            // flagged cells with map_id null (below), never to a guess.
            const fmLive = (window.gui && window.gui.fightManager)
                || window.fightManager || null;
            const altMaps = [];
            try {
                const cands = [iso && iso.mapData, mr && mr.map,
                               fmLive && fmLive.map, fmLive && fmLive.mapData];
                for (let ai = 0; ai < cands.length; ai++) {
                    const cand = cands[ai];
                    if (cand && cand !== map && altMaps.indexOf(cand) < 0) {
                        altMaps.push(cand);
                    }
                }
            } catch (eAlt) {}
            const neighbourOf = function (src, d) {
                try {
                    if (!src) return null;
                    const direct = src[keys[d]];
                    if (direct != null && Number(direct) > 0) return Number(direct);
                    const box = src.neighbours || src.neighbors;
                    if (box && typeof box === 'object') {
                        const boxed = box[d];
                        const bn = (boxed && typeof boxed === 'object')
                            ? (boxed.mapId != null ? boxed.mapId : boxed.id)
                            : boxed;
                        if (bn != null && Number(bn) > 0) return Number(bn);
                    }
                } catch (eNb) {}
                return null;
            };
            const byDir = {};
            let flagsAvailable = false;
            let cells = map.cells || [];
            if (!cells.length) {
                for (let ai = 0; ai < altMaps.length; ai++) {
                    if (altMaps[ai].cells && altMaps[ai].cells.length) {
                        cells = altMaps[ai].cells;
                        break;
                    }
                }
            }
            try {
                if (mr && typeof mr.getChangeMapFlags === 'function') {
                    flagsAvailable = true;
                    for (let c = 0; c < cells.length; c++) {
                        const flags = mr.getChangeMapFlags(c) || {};
                        for (let fi = 0; fi < dirs.length; fi++) {
                            const fd = dirs[fi];
                            if (!flags[fd]) continue;
                            if (!byDir[fd]) byDir[fd] = [];
                            byDir[fd].push(c);
                        }
                    }
                }
            } catch (e) {}
            let playerScene = null;
            try {
                if (playerCell != null && mr
                        && typeof mr.getCellSceneCoordinate === 'function') {
                    playerScene = mr.getCellSceneCoordinate(playerCell);
                }
            } catch (e) {}
            const nearest = function (list) {
                if (!playerScene || !mr
                        || typeof mr.getCellSceneCoordinate !== 'function') {
                    return list.slice();
                }
                return list.slice().sort(function (a, b) {
                    const ca = mr.getCellSceneCoordinate(a) || {};
                    const cb = mr.getCellSceneCoordinate(b) || {};
                    const da = (ca.x - playerScene.x) * (ca.x - playerScene.x)
                           + (ca.y - playerScene.y) * (ca.y - playerScene.y);
                    const db = (cb.x - playerScene.x) * (cb.x - playerScene.x)
                           + (cb.y - playerScene.y) * (cb.y - playerScene.y);
                    return da - db;
                });
            };
            // The tutorial gate belongs on the exits themselves. A caller that sees
            // only `left: 1234` cannot know the client will refuse that crossing, so
            // it walks to the edge and stalls. Carrying `blocked` lets the planner
            // route around it before spending the walk.
            let tutorial = null;
            try { tutorial = _agentTutorial(); } catch (e) { tutorial = null; }
            const gate = (tutorial && tutorial.can_change_map) || null;
            const neighbours = {};
            const exits = [];
            let exitsFallback = false;
            const walkTest = (mr && typeof mr.isWalkable === 'function')
                ? function (i) { return mr.isWalkable(i); } : null;
            const borderCache = {};
            for (let di = 0; di < dirs.length; di++) {
                const d = dirs[di];
                const raw = map[keys[d]];
                let nid = raw != null && Number(raw) > 0 ? Number(raw) : null;
                let viaFallback = false;
                if (nid == null) {
                    // The picked object names no neighbour on this edge:
                    // ask the page's other live map holders before giving
                    // up on the edge (see altMaps above).
                    for (let ai = 0; ai < altMaps.length && nid == null; ai++) {
                        nid = neighbourOf(altMaps[ai], d);
                    }
                    viaFallback = nid != null;
                }
                if (nid != null) neighbours[d] = nid;
                if (viaFallback) exitsFallback = true;
                let listed = (byDir[d] && byDir[d].length) ? byDir[d] : null;
                let inferred = viaFallback;
                if (!listed && nid != null) {
                    // No flagged cells on this edge: fall back to the border
                    // geometry. This build publishes `getChangeMapFlags` but
                    // no `c` bit on any cell (measured 2026-12-07: training
                    // hall 146801664 and both side rooms, 0 of 560 cells
                    // flagged), so gating the fallback on the function's
                    // ABSENCE left exits empty everywhere and every crossing
                    // fell through to interior-cell change requests the server
                    // refuses. Where flags exist but an edge has none flagged,
                    // the server may genuinely have no exit there (measured:
                    // every inferred bottom-row cell on 145490435 was refused)
                    // -- the edge-try rotation bounds that waste per cell.
                    // Border cells alone prove nothing without a neighbour
                    // id from some live object, so this stays gated on nid.
                    if (!borderCache[d]) {
                        borderCache[d] = _agentBorderCells(d, cells, walkTest);
                    }
                    listed = borderCache[d];
                    if (listed.length) inferred = true;
                }
                if (nid == null) {
                    // No live object names a destination on this edge, but
                    // the client's own change-map flags mark exit cells
                    // there: the exit is real, its destination is not ours
                    // to invent. Flagged cells only -- border geometry
                    // without a neighbour or a flag is not an exit.
                    if (listed && listed.length) {
                        exits.push({ direction: d, map_id: null,
                                     blocked: !!(gate && gate[d] === false),
                                     inferred: true,
                                     cells: nearest(listed).slice(0, 6) });
                        exitsFallback = true;
                    }
                    continue;
                }
                if (!listed || !listed.length) continue;
                exits.push({ direction: d, map_id: nid,
                             blocked: !!(gate && gate[d] === false),
                             inferred: inferred,
                             cells: nearest(listed).slice(0, 6) });
            }
            let npcs = [];
            try {
                npcs = _listNpcActors().slice(0, 20).map(function (n) {
                    return { npc_id: n.templateId, actor_id: n.contextualId,
                             cell: n.cell, name: n.name || null,
                             has_quest: !!n.has_quest,
                             has_exclamation: !!n.has_exclamation,
                             has_question: !!n.has_question,
                             quests_to_start: n.quests_to_start || [],
                             quests_to_valid: n.quests_to_valid || [] };
                });
            } catch (e) {}
            let interactives = [];
            try {
                interactives = _interactives().slice(0, 12).map(function (el) {
                    // `enabled_skills` is what tap.interactive needs when the
                    // renderer has not yet produced a skillInstanceUid for the
                    // element: the skill list is on the element itself, and a
                    // free-form objective can only be performed through it.
                    return { elem_id: el.elemId, cell: el.cell,
                             skill_uid: el.skillInstanceUid,
                             enabled_skills: (el.enabled_skills || []).slice(0, 4),
                             element_type_id: el.element_type_id,
                             is_door: !!el.is_door,
                             name: el.name || null };
                });
            } catch (e) {}
            // Terrain: the one static fact the world observation never carried.
            // Measured 2026-11-07: 0 of 11,452 recorded observations had it, while
            // the fight board has read these same bits since it was written. Bit 0
            // of a cell's `l` is walkable; the flags are static for a map, so pack
            // them once per map object and hand out the same string afterwards.
            // One bit per cell, four cells per hex digit: 560 cells -> 140 chars.
            let terrain = null;
            try {
                const tmap = (mr && mr.map) || (iso && iso.mapData) || null;
                const tcells = tmap && tmap.cells;
                if (tcells && tcells.length) {
                    let tcache = window.__agentTerrainCache;
                    if (!tcache || tcache.map !== tmap || tcache.len !== tcells.length) {
                        let hex = '';
                        for (let ts = 0; ts < tcells.length; ts += 4) {
                            let nibble = 0;
                            for (let tk = 0; tk < 4; tk++) {
                                const tix = ts + tk;
                                if (tix >= tcells.length) break;
                                const tflags = Number(tcells[tix] && tcells[tix].l) || 0;
                                if (tflags & 1) nibble |= (1 << tk);
                            }
                            hex += nibble.toString(16);
                        }
                        tcache = window.__agentTerrainCache = {
                            map: tmap, len: tcells.length, hex: hex };
                    }
                    terrain = tcache.hex;
                }
            } catch (eT) { terrain = null; }
            let allGroups = [];
            try { allGroups = _listMonsterGroups(); } catch (e) { allGroups = []; }
            return {
                map_id: mapId,
                cell: playerCell,
                x: coords.posX != null ? coords.posX : (pos.x != null ? pos.x : null),
                y: coords.posY != null ? coords.posY : (pos.y != null ? pos.y : null),
                terrain: terrain,
                neighbours: neighbours,
                exits: exits,
                exits_source: exitsFallback ? 'live-page-fallback' : 'map',
                doors: _agentDoorList(mapId),
                npcs: npcs,
                interactives: interactives,
                groups: allGroups.slice(0, 20),
                group_count: allGroups.length,
                groups_scan: window.__agentGroupScan || null,
                transition: {
                    outgoing: (window.__agentOutgoingRing || []).slice(-20),
                    incoming: _agentIncomingDeduped(),
                    map_info: window.__agentLastMapInfo || null,
                    no_move: window.__agentLastMapNoMove || null,
                    last_nav: window.__agentLastNav || null
                }
            };
        };

        // ------------------------------------------------------------------
        // Read-only advisor diagnostics.
        //
        // The spell/gear/market advisor runs beside the quest policy and needs
        // the live rows the client itself uses: owned spells and their grade,
        // the raw and derived spell-point budget, equipped items with their
        // real effect ids, set thresholds, and the server's average-price
        // table. Everything here only reads. No handler spends a point,
        // equips, buys, lists or sells.
        // ------------------------------------------------------------------
        const _agentDatabases = function() {
            try { return (window.gui && window.gui.databases) || null; }
            catch (e) { return null; }
        };
        const _agentDbTable = function(name) {
            const dbs = _agentDatabases();
            let t = dbs && dbs[name];
            return (t && typeof t === 'object') ? t : null;
        };
        const _agentDbRow = function(table, id) {
            const t = _agentDbTable(table);
            if (!t || id == null) return null;
            if (t[id] !== undefined && t[id] !== null) return t[id];
            const k = String(id);
            return (t[k] !== undefined && t[k] !== null) ? t[k] : null;
        };
        const _agentNum = function(v) {
            if (v === null || v === undefined || v === '') return null;
            const n = Number(v);
            return isFinite(n) ? n : null;
        };
        const _agentPick = function(row, names) {
            if (!row || typeof row !== 'object') return null;
            for (let i = 0; i < names.length; i++) {
                const v = row[names[i]];
                if (v !== undefined && v !== null) return v;
            }
            return null;
        };
        const _agentCap = function(v, lo, hi, dflt) {
            let n = _agentNum(v);
            if (n == null) n = dflt;
            return Math.max(lo, Math.min(hi, Math.floor(n)));
        };
        const _agentUpgradeCost = function(from, to) {
            // Total cost at grade L is L*(L-1)/2; the marginal L-1 -> L is L-1.
            const sum = function(n) { return n > 0 ? n * (n - 1) / 2 : 0; };
            return sum(to) - sum(from);
        };
        const _agentReadStat = function(v) {
            if (v === null || v === undefined) return null;
            if (typeof v === 'number') return { total: v };
            const out = { total: null, base: null, equipment: null,
                        bonus: null, additional: null };
            const call = function(fn) {
                try {
                    return (typeof v[fn] === 'function') ? _agentNum(v[fn]()) : null;
                } catch (e) { return null; }
            };
            out.total = call('getTotalStat');
            out.base = call('getBasePts');
            out.equipment = call('getEquipmentPts');
            out.bonus = call('getBonusPts');
            out.additional = call('getAdditionalPts');
            if (out.total == null) out.total = _agentNum(_agentPick(v, ['_total', 'total', 'value']));
            if (out.base == null) out.base = _agentNum(_agentPick(v, ['_base', 'base']));
            if (out.equipment == null) out.equipment = _agentNum(_agentPick(v, ['_objectsAndMountBonus', 'objectsAndMountBonus']));
            if (out.bonus == null) out.bonus = _agentNum(_agentPick(v, ['_alignGiftBonus', 'alignGiftBonus', '_bonus']));
            if (out.additional == null) out.additional = _agentNum(_agentPick(v, ['_additionnal', 'additionnal', '_additional']));
            return out;
        };
        function _agentExtractStats(chars) {
            const stats = { strength: 0, intelligence: 0, chance: 0, agility: 0, vitality: 0, wisdom: 0 };
            if (!chars) return stats;
            const readTotal = function(key) {
                if (!chars[key]) return 0;
                const r = _agentReadStat(chars[key]);
                if (r) {
                    if (r.total != null && !isNaN(r.total)) return Number(r.total);
                    if (r.base != null && !isNaN(r.base)) return Number(r.base);
                }
                return 0;
            };
            stats.strength = readTotal('strength');
            stats.intelligence = readTotal('intelligence');
            stats.chance = readTotal('chance');
            stats.agility = readTotal('agility');
            stats.vitality = readTotal('vitality');
            stats.wisdom = readTotal('wisdom');
            return stats;
        };
        function _agentPrimaryElement(stats, pd) {
            const s = stats || {};
            let str = Number(s.strength) || 0;
            let intl = Number(s.intelligence) || 0;
            let cha = Number(s.chance) || 0;
            let agi = Number(s.agility) || 0;
            const maxVal = Math.max(str, intl, cha, agi);

            const highest = [];
            if (str === maxVal && maxVal > 0) highest.push({ elem: 'earth', stat: 'strength', val: str });
            if (intl === maxVal && maxVal > 0) highest.push({ elem: 'fire', stat: 'intelligence', val: intl });
            if (cha === maxVal && maxVal > 0) highest.push({ elem: 'water', stat: 'chance', val: cha });
            if (agi === maxVal && maxVal > 0) highest.push({ elem: 'air', stat: 'agility', val: agi });

            if (highest.length === 1) return highest[0].elem;

            try {
                const mc = pd && pd.characters && pd.characters.mainCharacter;
                const sd = mc && mc.spellData;
                if (sd && typeof sd.getSpellListDependingOnGameMode === 'function') {
                    const elementOf = { 96: 'water', 97: 'earth', 98: 'air', 99: 'fire', 100: 'earth' };
                    const spells = sd.getSpellListDependingOnGameMode() || {};
                    let bestElem = null;
                    let bestScore = -1;
                    for (const k in spells) {
                        if (!Object.prototype.hasOwnProperty.call(spells, k)) continue;
                        const sp = spells[k];
                        if (!sp || !sp.spellLevel) continue;
                        const fx = sp.spellLevel.effects || [];
                        for (let i = 0; i < fx.length; i++) {
                            const e = fx[i] || {};
                            const el = elementOf[Number(e.effectId)];
                            if (!el) continue;
                            const mid = ((Number(e.diceNum) || 0) + (Number(e.diceSide) || 0)) / 2;
                            if (mid > bestScore) {
                                bestScore = mid;
                                bestElem = el;
                            }
                        }
                    }
                    if (bestElem) return bestElem;
                }
            } catch (eSpell) {}

            if (highest.length > 0) return highest[0].elem;
            return 'earth';
        };
        const _agentEffectList = function(list) {
            const out = [];
            if (!list) return out;
            let arr = list;
            if (Object.prototype.toString.call(list) !== '[object Array]') {
                if (typeof list !== 'object') return out;
                arr = [];
                for (const k in list) {
                    if (!Object.prototype.hasOwnProperty.call(list, k)) continue;
                    arr.push(list[k]);
                }
            }
            for (let i = 0; i < arr.length; i++) {
                const eff = arr[i];
                if (!eff || typeof eff !== 'object') continue;
                const db = eff.effect || eff.effectData || eff.template || null;
                let eid = _agentNum(_agentPick(eff, ['effectId', 'effect_id']));
                if (eid == null) eid = _agentNum(_agentPick(eff, ['id']));
                if (eid == null && db) eid = _agentNum(_agentPick(db, ['id', 'effectId']));
                const row = {
                    effect_id: eid,
                    element_id: _agentNum(_agentPick(eff, ['elementId', 'element_id'])),
                    dice_num: _agentNum(_agentPick(eff, ['diceNum', 'dice_num'])),
                    dice_side: _agentNum(_agentPick(eff, ['diceSide', 'dice_side'])),
                    value: _agentNum(_agentPick(eff, ['value'])),
                    duration: _agentNum(_agentPick(eff, ['duration'])),
                    delay: _agentNum(_agentPick(eff, ['delay'])),
                    characteristic: _agentNum(_agentPick(db || {}, ['characteristic'])),
                    description_id: _agentNum(_agentPick(db || {}, ['descriptionId', 'description_id'])),
                    category: _agentNum(_agentPick(db || {}, ['category'])),
                    bonus_type: _agentNum(_agentPick(db || {}, ['bonusType', 'bonus_type']))
                };
                out.push(row);
            }
            return out;
        };
        const _agentItemType = function(typeId) {
            const row = _agentDbRow('ItemTypes', typeId);
            if (!row) return null;
            return {
                id: _agentNum(_agentPick(row, ['id'])),
                name_id: _agentNum(_agentPick(row, ['nameId', 'name_id'])),
                super_type_id: _agentNum(_agentPick(row, ['superTypeId', 'super_type_id'])),
                category: _agentNum(_agentPick(row, ['category']))
            };
        };
        // superTypeId -> equippable positions, copied from the bundle's
        // itemTypePositions table (the chat module). This is the only reliable
        // weapon/hat/cape test: superTypeId is the type family, typeId is the
        // concrete item type.
        const _agentTypePositions = {
            1: [0], 2: [1], 3: [2, 4], 4: [3], 5: [5], 7: [15],
            8: [1], 10: [6], 11: [7], 12: [8],
            13: [9, 10, 11, 12, 13, 14], 15: [20], 16: [21],
            17: [22, 23], 18: [24, 25], 19: [26], 20: [27], 21: [16],
            23: [32], 24: [31], 26: [28], 27: [29], 28: [30]
        };
        const _agentItemRow = function(gid, withEffects) {
            gid = _agentNum(gid);
            const row = _agentDbRow('Items', gid);
            if (!row) return { gid: gid, db: false };
            const typeId = _agentNum(_agentPick(row, ['typeId', 'type_id']));
            const typeRow = _agentItemType(typeId);
            let sets = _agentPick(row, ['itemSetIds', 'setIds', 'itemSetId', 'setId']);
            if (Object.prototype.toString.call(sets) !== '[object Array]') {
                sets = (sets != null) ? [sets] : [];
            }
            const setIds = [];
            for (let i = 0; i < sets.length; i++) {
                const sid = _agentNum(sets[i]);
                if (sid != null && sid > 0) setIds.push(sid);
            }
            const out = {
                gid: gid,
                db: true,
                name_id: _agentNum(_agentPick(row, ['nameId', 'name_id'])),
                type_id: typeId,
                super_type_id: typeRow ? typeRow.super_type_id : null,
                item_type: typeRow,
                level: _agentNum(_agentPick(row, ['level'])),
                set_ids: setIds,
                possible_positions: _agentTypePositions[typeRow ? typeRow.super_type_id : -1] || [],
                is_weapon: !!(typeRow && (typeRow.super_type_id === 2
                        || typeRow.super_type_id === 23)),
                two_handed: !!_agentPick(row, ['twoHanded', 'two_handed']),
                ap_cost: _agentNum(_agentPick(row, ['apCost', 'ap_cost'])),
                min_range: _agentNum(_agentPick(row, ['minRange', 'min_range'])),
                max_range: _agentNum(_agentPick(row, ['maxRange', 'max_range', 'range'])),
                critical_hit_probability: _agentNum(_agentPick(row, ['criticalHitProbability', 'critical_hit_probability'])),
                criteria: _agentPick(row, ['criteria']),
                is_legendary: !!_agentPick(row, ['isLegendary', 'is_legendary']),
                raw_keys: Object.keys(row).slice(0, 30)
            };
            if (withEffects) {
                out.effects = _agentEffectList(_agentPick(row, ['possibleEffects', 'effects']));
            }
            return out;
        };
        const _agentItemInstance = function(item, withEffects) {
            if (!item || typeof item !== 'object') return null;
            const gid = _agentNum(_agentPick(item, ['objectGID', 'objectGid', 'object_gid', 'gid']));
            const uid = _agentNum(_agentPick(item, ['objectUID', 'objectUid', 'object_uid', 'uid']));
            const out = {
                uid: uid,
                gid: gid,
                quantity: _agentNum(_agentPick(item, ['quantity', 'qty'])) || 1,
                position: _agentNum(_agentPick(item, ['position'])),
                template: gid != null ? _agentItemRow(gid, false) : null
            };
            if (withEffects) {
                out.effects = _agentEffectList(item.effects || item.effectsMap);
            }
            return out;
        };
        const _agentSpellLevelRow = function(spell, levelId) {
            try {
                const tables = spell && spell._tables;
                let map = tables && (tables.spellLevels || tables.SpellLevels);
                if (map && typeof map === 'object' && map[levelId] != null) {
                    return map[levelId];
                }
            } catch (e) {}
            return _agentDbRow('SpellLevels', levelId);
        };
        const _agentSpellEntry = function(spell, playerLevel, withGrades, withEffects) {
            if (!spell) return null;
            const id = _agentNum(_agentPick(spell, ['id']));
            let nameId = null, breed = null, isItem = false, level = null;
            try { if (typeof spell.getProperty === 'function') nameId = _agentNum(spell.getProperty('nameId')); } catch (e) {}
            try { if (typeof spell.getProperty === 'function') breed = _agentNum(spell.getProperty('spellBreed')); } catch (e) {}
            try { isItem = !!spell.isItem; } catch (e) {}
            try { level = _agentNum(spell.level); } catch (e) {}
            let levelIds = [];
            try {
                if (Object.prototype.toString.call(spell.spellLevels) === '[object Array]') {
                    levelIds = spell.spellLevels;
                }
            } catch (e) {}
            const maxGrade = levelIds.length || 6;
            let maxForLevel = 0;
            const grades = [];
            for (let i = 0; i < levelIds.length; i++) {
                const lr = _agentSpellLevelRow(spell, levelIds[i]);
                const minLvl = lr ? _agentNum(_agentPick(lr, ['minPlayerLevel', 'min_player_level'])) : null;
                if (lr && minLvl != null && playerLevel != null && playerLevel >= minLvl) {
                    maxForLevel = i + 1;
                }
                if (withGrades) {
                    const grade = {
                        grade: i + 1,
                        level_id: _agentNum(levelIds[i]),
                        min_player_level: minLvl,
                        ap_cost: lr ? _agentNum(_agentPick(lr, ['apCost', 'ap_cost'])) : null,
                        min_range: lr ? _agentNum(_agentPick(lr, ['minRange', 'min_range'])) : null,
                        max_range: lr ? _agentNum(_agentPick(lr, ['maxRange', 'max_range', 'range'])) : null,
                        max_cast_per_turn: lr ? _agentNum(_agentPick(lr, ['maxCastPerTurn', 'max_cast_per_turn', 'castsPerTurn'])) : null,
                        max_cast_per_target: lr ? _agentNum(_agentPick(lr, ['maxCastPerTarget', 'max_cast_per_target'])) : null,
                        max_cast_per_fight: lr ? _agentNum(_agentPick(lr, ['maxCastPerFight', 'max_cast_per_fight'])) : null,
                        critical_hit_probability: lr ? _agentNum(_agentPick(lr, ['criticalHitProbability', 'critical_hit_probability'])) : null,
                        critical_failure_probability: lr ? _agentNum(_agentPick(lr, ['criticalFailureProbability', 'critical_failure_probability'])) : null,
                        cast_in_line: lr ? !!_agentPick(lr, ['castInLine', 'cast_in_line']) : null,
                        cast_in_diagonal: lr ? !!_agentPick(lr, ['castInDiagonal', 'cast_in_diagonal']) : null,
                        cast_test_los: lr ? !!_agentPick(lr, ['castTestLos', 'cast_test_los']) : null,
                        range_can_be_boosted: lr ? !!_agentPick(lr, ['rangeCanBeBoosted', 'range_can_be_boosted']) : null
                    };
                    if (withEffects && lr) {
                        grade.effects = _agentEffectList(lr.effects);
                        grade.critical_effects = _agentEffectList(lr.criticalEffect || lr.criticalEffects);
                    }
                    grades.push(grade);
                }
            }
            const cur = level != null ? level : 0;
            // A spell that is already at grade 3 was unlockable at that grade even
            // if a level row could not be read; never report a cap below the
            // level the server itself gave us.
            if (maxForLevel < cur) maxForLevel = cur;
            if (playerLevel == null && levelIds.length) maxForLevel = maxGrade;
            if (maxForLevel > maxGrade) maxForLevel = maxGrade;
            return {
                spell_id: id,
                name_id: nameId,
                breed_id: breed,
                is_item: isItem,
                level: cur,
                unlocked: cur > 0,
                max_grade: maxGrade,
                max_grade_for_level: maxForLevel,
                next_grade_available: maxForLevel > cur,
                upgrade_cost: (cur > 0 && maxForLevel > cur)
                    ? _agentUpgradeCost(cur, cur + 1) : null,
                refund_if_lowered: cur > 1 ? _agentUpgradeCost(1, cur) - _agentUpgradeCost(1, cur - 1) : 0,
                total_cost_at_level: _agentUpgradeCost(1, cur),
                grades: withGrades ? grades : undefined
            };
        };
        const _agentPositionName = function(pos) {
            const names = {
                0: 'amulet', 1: 'weapon', 2: 'ring_left', 3: 'belt',
                4: 'ring_right', 5: 'boots', 6: 'hat', 7: 'cape',
                8: 'pet', 9: 'dofus_1', 10: 'dofus_2', 11: 'dofus_3',
                12: 'dofus_4', 13: 'dofus_5', 14: 'dofus_6',
                15: 'shield', 16: 'mount', 20: 'mutation', 21: 'boost_food',
                22: 'bonus_1', 23: 'bonus_2', 24: 'malus_1', 25: 'malus_2',
                26: 'roleplay_buff', 27: 'follower', 28: 'cosmetic_hat',
                29: 'cosmetic_cape', 30: 'cosmetic_pet', 31: 'cosmetic_shield',
                32: 'cosmetic_weapon', 61: 'emblem_1', 62: 'emblem_2',
                63: 'not_equipped'
            };
            return names[pos] || ('position_' + pos);
        };
        const _agentCharacterReport = function(args) {
            args = args || {};
            let pd = null, base = {}, pos = {}, coords = {}, main = null, chars = {};
            try { pd = (window.gui && window.gui.playerData) || null; } catch (e) {}
            try { base = (pd && pd.characterBaseInformations) || {}; } catch (e) {}
            try { pos = (pd && pd.position) || {}; } catch (e) {}
            try { coords = pos.coordinates || {}; } catch (e) {}
            try { main = pd && pd.characters && pd.characters.mainCharacter; } catch (e) {}
            try { chars = (main && main.characteristics) || {}; } catch (e) {}
            let level = _agentNum(_agentPick(base, ['level', 'experienceLevel']));
            if (level == null) level = _agentNum(_agentPick(chars, ['level']));
            const statNames = ['strength', 'intelligence', 'chance', 'agility',
                'wisdom', 'vitality', 'actionPoints', 'movementPoints', 'range',
                'damagesBonusPercent', 'criticalHit', 'criticalDamageBonus',
                'healBonus', 'damageBonus', 'earthDamageBonus', 'fireDamageBonus',
                'waterDamageBonus', 'airDamageBonus', 'neutralDamageBonus',
                'earthElementReduction', 'fireElementReduction',
                'waterElementReduction', 'airElementReduction',
                'neutralElementReduction', 'earthElementResistPercent',
                'fireElementResistPercent', 'waterElementResistPercent',
                'airElementResistPercent', 'neutralElementResistPercent',
                'actionPointsCurrent', 'movementPointsCurrent', 'lifePoints',
                'maxLifePoints', 'effectiveMaxLifePoints', 'experience',
                'experienceLevelFloor', 'experienceNextLevelFloor'];
            const stats = {};
            for (let si = 0; si < statNames.length; si++) {
                const key = statNames[si];
                if (chars[key] !== undefined && chars[key] !== null) {
                    stats[key] = _agentReadStat(chars[key]);
                }
            }
            const out = {
                at: Date.now(),
                character: {
                    id: _agentNum(_agentPick(base, ['id'])),
                    name: _agentPick(base, ['name']),
                    level: level,
                    breed: _agentPick(base, ['breed']),
                    sex: _agentPick(base, ['sex'])
                },
                position: {
                    map_id: _agentNum(_agentPick(pos, ['mapId', 'map_id'])),
                    cell: _agentNum(_agentPick(pos, ['cell', 'cellId'])),
                    x: _agentNum(_agentPick(coords, ['posX', 'x'])),
                    y: _agentNum(_agentPick(coords, ['posY', 'y']))
                },
                stats: stats,
                stat_keys: Object.keys(chars).slice(0, 100)
            };
            let inv = null;
            try { inv = pd && pd.inventory; } catch (e) {}
            out.inventory = inv ? {
                kamas: _agentNum(inv.kamas),
                weight: _agentNum(inv.weight),
                max_weight: _agentNum(inv.maxWeight),
                object_count: inv.objects ? Object.keys(inv.objects).length : null,
                // The advisor needs to tell an owned set piece from one it has
                // to price on the market. Set-level counts are not enough: a
                // set can be complete but unequipped. Keyed by gid, capped so a
                // hoarder's inventory cannot turn a read-only report into a
                // multi-megabyte response.
                gids: {}
            } : null;

            let spellData = null;
            try { spellData = main && main.spellData; } catch (e) {}
            let used = null;
            try {
                if (spellData && typeof spellData.getUsedSpellPoints === 'function') {
                    used = _agentNum(spellData.getUsedSpellPoints());
                }
            } catch (e) {}
            const rawSpells = _agentNum(_agentPick(chars, ['spellsPoints']));
            const rawAccount = _agentNum(_agentPick(chars, ['accountSpellsPoints']));
            const budget = level != null ? level - 1 : null;
            out.points = {
                level: level,
                used_spell_points: used,
                character_budget: budget,
                character_cap_left: (budget != null && used != null) ? budget - used : null,
                raw_spells_points: rawSpells,
                raw_account_spells_points: rawAccount,
                stats_points_raw: _agentNum(_agentPick(chars, ['statsPoints'])),
                remaining_if_raw_is_balance:
                    (rawSpells != null || rawAccount != null)
                        ? ((rawSpells || 0) + (rawAccount || 0)) : null,
                note: 'raw_*_spells_points are what the server sent; character_cap_left is ' +
                      '(level-1) - used, the bundle calculateAttribution cap. Compare the two ' +
                      'once on a live character to fix the interpretation.'
            };

            let spells = [];
            try {
                const smap = spellData && spellData.spells;
                for (const sid in smap) {
                    if (!Object.prototype.hasOwnProperty.call(smap, sid)) continue;
                    const sp = smap[sid];
                    if (!sp) continue;
                    if (sp.isItem && !args.include_item_spells) continue;
                    const entry = _agentSpellEntry(sp, level, args.spell_grades !== false,
                                                 !!args.spell_effects);
                    if (entry) spells.push(entry);
                }
            } catch (e) { out.spells_error = String(e); }
            spells.sort(function(a, b) { return (a.spell_id || 0) - (b.spell_id || 0); });
            out.spells = spells;

            let equipment = [];
            const equippedSets = {};
            const ownedBySet = {};
            try {
                const eq = (inv && inv.equippedItems) || {};
                for (const pk in eq) {
                    if (!Object.prototype.hasOwnProperty.call(eq, pk)) continue;
                    const inst = _agentItemInstance(eq[pk], true);
                    if (!inst) continue;
                    inst.position_name = _agentPositionName(_agentNum(pk));
                    equipment.push(inst);
                    const setIds = (inst.template && inst.template.set_ids) || [];
                    for (let q = 0; q < setIds.length; q++) {
                        equippedSets[setIds[q]] = (equippedSets[setIds[q]] || 0) + 1;
                    }
                }
                const objs = (inv && inv.objects) || {};
                let seen = 0;
                for (const ok in objs) {
                    if (!Object.prototype.hasOwnProperty.call(objs, ok)) continue;
                    if (seen++ > 2000) break;
                    const oi = objs[ok];
                    let og = _agentNum(_agentPick(oi, ['objectGID', 'objectGid', 'gid']));
                    if (og == null) continue;
                    const tpl = _agentItemRow(og, false);
                    const sids = tpl.set_ids || [];
                    let qty = _agentNum(_agentPick(oi, ['quantity', 'qty'])) || 1;
                    if (out.inventory && out.inventory.gids
                            && Object.keys(out.inventory.gids).length < 2000) {
                        out.inventory.gids[og] = (out.inventory.gids[og] || 0) + qty;
                    }
                    for (let r = 0; r < sids.length; r++) {
                        if (!ownedBySet[sids[r]]) ownedBySet[sids[r]] = { gids: {}, qty: 0 };
                        ownedBySet[sids[r]].gids[og] = true;
                        ownedBySet[sids[r]].qty += qty;
                    }
                }
            } catch (e) { out.equipment_error = String(e); }
            equipment.sort(function(a, b) { return (a.position || 0) - (b.position || 0); });
            out.equipment = equipment;

            const setsOut = [];
            try {
                for (const setId in equippedSets) {
                    if (!Object.prototype.hasOwnProperty.call(equippedSets, setId)) continue;
                    const setRow = _agentDbRow('ItemSets', setId) || null;
                    const count = equippedSets[setId];
                    let pieces = (setRow && _agentPick(setRow, ['items'])) || [];
                    if (Object.prototype.toString.call(pieces) !== '[object Array]') pieces = [];
                    const effectsByCount = (setRow && _agentPick(setRow, ['effects'])) || [];
                    let active = [];
                    if (Object.prototype.toString.call(effectsByCount) === '[object Array]'
                            && effectsByCount.length) {
                        const idx = Math.min(Math.max(count - 1, 0), effectsByCount.length - 1);
                        active = _agentEffectList(effectsByCount[idx]);
                    }
                    const missing = [];
                    for (let pi = 0; pi < pieces.length; pi++) {
                        const pg = _agentNum(pieces[pi]);
                        let isOn = false;
                        for (let ei = 0; ei < equipment.length; ei++) {
                            if (equipment[ei].gid === pg) { isOn = true; break; }
                        }
                        if (!isOn) missing.push(pg);
                    }
                    setsOut.push({
                        set_id: _agentNum(setId),
                        name_id: setRow ? _agentNum(_agentPick(setRow, ['nameId', 'name_id'])) : null,
                        equipped_count: count,
                        piece_ids: pieces,
                        missing_ids: missing,
                        owned_piece_count: ownedBySet[setId]
                            ? Object.keys(ownedBySet[setId].gids).length : count,
                        owned_quantity: ownedBySet[setId] ? ownedBySet[setId].qty : null,
                        active_effects: active,
                        bonus_is_secret: !!(setRow && _agentPick(setRow, ['bonusIsSecret', 'bonus_is_secret']))
                    });
                }
            } catch (e) { out.sets_error = String(e); }
            setsOut.sort(function(a, b) { return b.equipped_count - a.equipped_count; });
            out.sets = setsOut;

            const dbs = _agentDatabases();
            const counts = {};
            const names = ['Items', 'ItemSets', 'ItemTypes', 'Effects', 'Spells', 'SpellLevels'];
            for (let ni = 0; ni < names.length; ni++) {
                let tb = dbs && dbs[names[ni]];
                counts[names[ni]] = (tb && typeof tb === 'object')
                    ? Object.keys(tb).length : null;
            }
            out.db = {
                available: !!dbs,
                counts: counts,
                effect_sample_ids: (dbs && dbs.Effects)
                    ? Object.keys(dbs.Effects).slice(0, 20).map(Number) : null
            };
            return _agentResult(!!main, out, main ? null : 'mainCharacter is not loaded (not in world?)');
        };
        const _agentItemDbReport = function(args) {
            args = args || {};
            const dbs = _agentDatabases();
            const table = dbs && dbs.Items;
            if (!table) return _agentResult(false, null, 'Items database is not loaded');
            let gid = _agentNum(args.gid);
            const gids = {};
            if (Object.prototype.toString.call(args.gids) === '[object Array]') {
                for (let gi = 0; gi < args.gids.length && gi < 200; gi++) {
                    const gv = _agentNum(args.gids[gi]);
                    if (gv != null) gids[gv] = true;
                }
            }
            const levelMin = _agentNum(args.level_min);
            const levelMax = _agentNum(args.level_max);
            const typeId = _agentNum(args.type_id);
            const setId = _agentNum(args.set_id);
            const offset = _agentCap(args.offset, 0, 2147483647, 0);
            const limit = _agentCap(args.limit, 1, 200, 50);
            const withEffects = args.with_effects !== false;
            const matched = [];
            for (const k in table) {
                if (!Object.prototype.hasOwnProperty.call(table, k)) continue;
                const row = table[k];
                if (!row || typeof row !== 'object') continue;
                let id = _agentNum(_agentPick(row, ['id']));
                if (id == null) id = _agentNum(k);
                if (gid != null && id !== gid) continue;
                if (gid == null && Object.keys(gids).length && !gids[id]) continue;
                let lvl = _agentNum(_agentPick(row, ['level']));
                if (levelMin != null && (lvl == null || lvl < levelMin)) continue;
                if (levelMax != null && (lvl == null || lvl > levelMax)) continue;
                if (typeId != null && _agentNum(_agentPick(row, ['typeId', 'type_id'])) !== typeId) continue;
                if (setId != null) {
                    let sets = _agentPick(row, ['itemSetIds', 'setIds', 'itemSetId', 'setId']);
                    if (Object.prototype.toString.call(sets) !== '[object Array]') sets = sets != null ? [sets] : [];
                    let hit = false;
                    for (let s = 0; s < sets.length; s++) {
                        if (_agentNum(sets[s]) === setId) { hit = true; break; }
                    }
                    if (!hit) continue;
                }
                matched.push(id);
                if (gid != null || Object.keys(gids).length) {
                    if (matched.length >= 200) break;
                }
            }
            matched.sort(function(a, b) { return a - b; });
            const page = matched.slice(offset, offset + limit);
            const rows = [];
            for (let p = 0; p < page.length; p++) {
                rows.push(_agentItemRow(page[p], withEffects));
            }
            return _agentResult(true, {
                total_matched: matched.length,
                offset: offset,
                limit: limit,
                rows: rows
            });
        };
        const _agentEffectDbReport = function(args) {
            args = args || {};
            const dbs = _agentDatabases();
            const table = dbs && dbs.Effects;
            if (!table) return _agentResult(false, null, 'Effects database is not loaded');
            let wanted = [];
            const seen = {};
            if (Object.prototype.toString.call(args.ids) === '[object Array]') {
                for (let i = 0; i < args.ids.length && wanted.length < 60; i++) {
                    const id = _agentNum(args.ids[i]);
                    if (id != null && !seen[id]) { seen[id] = true; wanted.push(id); }
                }
            }
            const allIds = Object.keys(table);
            const out = {
                count: allIds.length,
                sample_ids: allIds.slice(0, 40).map(Number),
                rows: [],
                keys: null
            };
            if (!wanted.length) {
                const limit = _agentCap(args.limit, 1, 60, 20);
                const offset = _agentCap(args.offset, 0, allIds.length, 0);
                wanted = allIds.slice(offset, offset + limit).map(Number);
            }
            const keySet = {};
            for (let w = 0; w < wanted.length; w++) {
                const row = _agentDbRow('Effects', wanted[w]);
                if (!row || typeof row !== 'object') {
                    out.rows.push({ effect_id: wanted[w], db: false });
                    continue;
                }
                const item = { effect_id: wanted[w], db: true };
                for (const f in row) {
                    if (!Object.prototype.hasOwnProperty.call(row, f)) continue;
                    let v = row[f];
                    if (v === null || v === undefined) continue;
                    if (typeof v === 'object') continue;
                    if (Object.keys(keySet).length < 40) keySet[f] = true;
                    item[f] = v;
                }
                out.rows.push(item);
            }
            out.keys = Object.keys(keySet);
            return _agentResult(true, out);
        };
        const _agentMarketCapture = function(args) {
            args = args || {};
            const now = Date.now();
            let refreshed = false;
            let requestError = null;
            if (args.refresh) {
                if (!__PriceCache.averageRequestedAt
                        || now - __PriceCache.averageRequestedAt > 120000) {
                    const r = _cmSend('ObjectAveragePricesGetMessage', {});
                    if (r.ok) {
                        __PriceCache.averageRequestedAt = now;
                        refreshed = true;
                    } else {
                        requestError = r.error;
                    }
                }
            }
            const avg = __PriceCache.average;
            const gids = [];
            if (Object.prototype.toString.call(args.gids) === '[object Array]') {
                for (let i = 0; i < args.gids.length && i < 500; i++) {
                    const g = _agentNum(args.gids[i]);
                    if (g != null) gids.push(g);
                }
            }
            const total = Object.keys(avg).length;
            const offset = _agentCap(args.offset, 0, Math.max(total, 0), 0);
            const limit = _agentCap(args.limit, 1, 20000, 2000);
            const prices = [];
            if (gids.length) {
                for (let gi = 0; gi < gids.length; gi++) {
                    if (avg[gids[gi]] != null) prices.push([gids[gi], avg[gids[gi]]]);
                }
            } else {
                const ids = Object.keys(avg).map(Number).sort(function(a, b) { return a - b; });
                const page = ids.slice(offset, offset + limit);
                for (let p = 0; p < page.length; p++) {
                    prices.push([page[p], avg[page[p]]]);
                }
            }
            const listingGids = gids.length ? gids
                : Object.keys(__PriceCache.listings).map(Number).slice(0, limit);
            const listingLimit = _agentCap(args.listing_limit, 0, 500, 200);
            const listings = {};
            let listingCount = 0;
            for (let li = 0; li < listingGids.length && listingCount < listingLimit; li++) {
                const st = __PriceCache.stats(listingGids[li]);
                if (st) {
                    listings[listingGids[li]] = st;
                    listingCount++;
                }
            }
            return _agentResult(true, {
                captured_at: now,
                average_at: __PriceCache.averageAt || null,
                average_age_ms: __PriceCache.averageAt ? now - __PriceCache.averageAt : null,
                average_count: total,
                listing_count: Object.keys(__PriceCache.listings).length,
                listing_at: __PriceCache.listingAt || null,
                requested: refreshed,
                request_error: requestError,
                gids: gids.length ? gids : null,
                offset: offset,
                limit: limit,
                returned: prices.length,
                prices: prices,
                listings: listings
            });
        };

        // The windows the client itself reports as open, by the names its window
        // manager uses ("grimoire > quests", "worldMap"). Read-only.
        const _agentWindowManager = function() {
            try {
                const wc = window.gui && window.gui.windowsContainer;
                let mgr = wc && wc.windowManager;
                if (!mgr && wc) {
                    const kids = wc._childrenList || [];
                    for (let i = 0; i < kids.length && !mgr; i++) {
                        if (kids[i] && kids[i].windowManager) mgr = kids[i].windowManager;
                    }
                }
                return mgr || null;
            } catch (e) {}
            return null;
        };
        const _agentOpenWindows = function() {
            try {
                const mgr = _agentWindowManager();
                if (mgr && typeof mgr.getOpenWindows === 'function') {
                    const list = mgr.getOpenWindows();
                    if (Object.prototype.toString.call(list) === '[object Array]') {
                        return list.map(String);
                    }
                }
            } catch (e) {}
            return null;
        };
        // The menu bar as the client renders it: key, localized label, position.
        // The planner used to hold a French→key table; the label is published
        // data, so read it here and let the loop learn it instead.
        const _agentMenuIcons = function() {
            const out = [];
            let nodes = null;
            try { nodes = document.querySelectorAll('[class*="menuIcon"]'); }
            catch (e) { nodes = null; }
            for (let i = 0; nodes && i < nodes.length; i++) {
                const el = nodes[i];
                const r = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
                if (!r || !r.width || !r.height) continue;
                const cls = String(el.className || '');
                const m = cls.match(/menuIcon([A-Za-z]+)/);
                let label = '';
                try {
                    label = String(el.getAttribute('aria-label') || el.getAttribute('title')
                                  || el.getAttribute('data-title') || el.getAttribute('alt') || '');
                } catch (eLab) { label = ''; }
                if (!label) {
                    try {
                        let txt = '';
                        for (let c = 0; c < el.childNodes.length; c++) {
                            if (el.childNodes[c].nodeType === 3) txt += el.childNodes[c].nodeValue;
                        }
                        if (!txt && el.textContent) txt = String(el.textContent);
                        label = txt.replace(/\s+/g, ' ').trim();
                    } catch (eTxt) { label = ''; }
                }
                out.push({ key: m ? m[1] : null,
                           label: label.slice(0, 70) || null,
                           class: cls.slice(0, 80),
                           disabled: /(?:^|\s)disabled(?:\s|$)/.test(cls),
                           x: Math.round(r.left + r.width / 2),
                           y: Math.round(r.top + r.height / 2) });
            }
            return out.slice(0, 40);
        };
        // Close one named window through the client's own manager. The tutorial's
        // shop step ends on SHOP_LOADED, which the shop fires when it *opens* and
        // its articles arrive (bundle: scenario endingCondition(e) { return
        // e === conditionTypeEnum.SHOP_LOADED }), so re-pressing the floating shop
        // button while "market > shop" is already open is a no-op the step never
        // sees. Closing first makes the press an opening again.
        const _agentCloseWindow = function(name) {
            const mgr = _agentWindowManager();
            if (!mgr || typeof mgr.close !== 'function') return false;
            // getOpenWindows reports display paths ("grimoire > spells": window
            // id, then its opened tab), but getWindow/close take the plain id.
            // Passing the display path made every tabbed window unclosable
            // while reporting it open (measured live). Strip the tab suffix.
            const id = String(name == null ? '' : name).split(' > ')[0].trim();
            if (!id) return false;
            let win = null;
            try {
                win = typeof mgr.getWindow === 'function' ? mgr.getWindow(id) : null;
            } catch (e) { win = null; }
            if (!win || !win.openState) return false;
            try { mgr.close(id); return true; } catch (e2) { return false; }
        };
        // A permanently banned guest is not a cooldown: no wait makes the next
        // press succeed, and every press is another auth attempt. The client's own
        // popup is the only place this is stated, so read it from the visible text
        // once and let the caller stop instead of retrying.
        let _agentLoginBanAt = 0;
        let _agentLoginBanText = { banned: false };
        let _agentLoginBanCacheGuest = null;
        const _agentLoginBan = function() {
            const now = Date.now();
            const guest = _loginBanGuest();
            if (now - _agentLoginBanAt < 2000 && guest === _agentLoginBanCacheGuest) {
                return _agentLoginBanText;
            }
            _agentLoginBanAt = now;
            _agentLoginBanCacheGuest = guest;
            _agentLoginBanText = { banned: false };
            // The durable verdict comes first: the popup and __dfLastAuth are gone
            // after the reload that follows a refusal, but the record is not.
            const stored = _readLoginBan();
            if (stored) {
                _agentLoginBanText = {
                    banned: true,
                    text: ('stored ' + (stored.reason || 'BAN')
                           + ' for ' + (stored.guest_login || 'guest')).slice(0, 160),
                    at: now,
                    via: 'stored'
                };
                return _agentLoginBanText;
            }
            try {
                const body = document.body;
                const txt = body && typeof body.innerText === 'string' ? body.innerText : '';
                const m = txt.match(/(?:permanently banned|permanently suspended|account (?:has been|is) banned|banni(?:e)? d[ée]finitivement|compte[^\n]{0,40}banni|access (?:has been )?revoked|accessdenied|ui\.popup\.accessdenied|acc[eè]s r[ée]voqu[ée])/i);
                if (m) {
                    _agentLoginBanText = {
                        banned: true,
                        text: String(m[0]).replace(/\s+/g, ' ').trim().slice(0, 160),
                        at: now
                    };
                    _noteLoginBan({ banned: true, reason: String(m[0]).slice(0, 40),
                                    text: _agentLoginBanText.text, at: now, via: 'dom' });
                }
                // The popup itself can be gone (a reload wipes the DOM) while the
                // refusal is still on record: the login cooldown persists the reason
                // it was armed with. An access-denied reason is the same verdict as
                // the popup -- waiting cannot fix it -- so it reads as a ban too.
                if (!_agentLoginBanText.banned) {
                    try {
                        const cool = _loginCooldown();
                        const why = cool && String(cool.reason || '');
                        if (why && /accessdenied|access has been revoked|ui\.popup\.accessdenied/i.test(why)) {
                            _agentLoginBanText = {
                                banned: true,
                                text: why.replace(/\s+/g, ' ').trim().slice(0, 160),
                                at: now
                            };
                            _noteLoginBan({ banned: true, reason: 'ACCESSDENIED',
                                            text: _agentLoginBanText.text, at: now, via: 'cooldown' });
                        }
                    } catch (eCool) {}
                }
                // The auth service states the ban before any popup exists:
                // POST .../Api/CreateApiKey -> 401 {"reason":"BAN"}. The DOM-only
                // check reported banned:false while the server had already refused.
                if (!_agentLoginBanText.banned) {
                    try {
                        const af = window.__dfLastAuth;
                        const reason = af && String(af.reason || '');
                        if (reason && /^(BAN|ACCESSDENIED|ACCESS_DENIED)$/i.test(reason)) {
                            _agentLoginBanText = {
                                banned: true,
                                text: ('auth ' + (af.status || '') + ' ' + reason
                                       + ' (' + (af.host || 'auth') + ')').replace(/\s+/g, ' ').trim().slice(0, 160),
                                at: now,
                                via: 'auth_response'
                            };
                            _noteLoginBan({ banned: true, reason: reason,
                                            status: af.status, host: af.host,
                                            text: _agentLoginBanText.text,
                                            at: now, via: 'auth_response' });
                        }
                    } catch (eAuthBan) {}
                }
            } catch (e) {}
            return _agentLoginBanText;
        };
        // A window object, but only while it is open: the tutorial helpers all
        // gate on `openState` before pointing at anything inside.
        const _agentOpenWindowObject = function(name) {
            try {
                const mgr = _agentWindowManager();
                const win = mgr && typeof mgr.getWindow === 'function'
                    ? mgr.getWindow(name) : null;
                return win && win.openState ? win : null;
            } catch (e) {}
            return null;
        };
        // Controls the client's own tutorial hints point at, reachable only
        // through its objects (no stable CSS class). Each name mirrors a bundle
        // hint helper exactly; the helper is the specification, not a guess:
        //   contextual_menu:N -> getContextMenu("interactive").actionsContainer
        //                        .getChildren()[N]
        //   npc_menu:N        -> getContextMenu("npc").actionsContainer
        //                        .getChildren()[N]
        //   trade_validate    -> getWindow("tradeWithNPC").getValidateBtn()
        //   trade_slot        -> getWindow("tradeWithPlayerAndNPCInventory")
        //                        .getStorageFirstSlotForTuto()
        //   craft_recipe      -> getWindow("crafting").getFirstRecipe().craftButton
        //   craft_merge       -> getWindow("crafting").getMergeBtn()
        //   craft_slot        -> getWindow(<correct craft inventory>)
        //                        .getStorageFirstSlotForTuto()
        //   shop_category:N   -> getWindow("bidHouseShop").getCategoryDom(N)
        //   shop_item:N       -> getWindow("bidHouseShop").getItemInSaleDom(N)
        //   sell_info         -> getWindow("tradeStorage").infoButton
        //   bestiary_monster  -> grimoire tab bestiary: getMonsterWithDrop([drop])
        //   bestiary_drop     -> getDropDomFromMonster(getMonsterWithDrop([drop]))
        const _agentClientTarget = function(name) {
            try {
                const parts = String(name || '').split(':');
                let kind = parts[0];
                const arg = parts.length > 1 ? parts[1] : null;
                let idx = arg != null && /^\d+$/.test(arg) ? parseInt(arg, 10) : null;
                if (kind === 'challenge') {
                    const g = window.gui;
                    const slot = g && g.challengeIndicator && g.challengeIndicator.challengeSlot;
                    return slot ? (slot.rootElement || slot) : null;
                }
                if (kind === 'contextual_menu' || kind === 'npc_menu') {
                    const wmC = _agentWindowManager();
                    const menu = wmC && typeof wmC.getContextMenu === 'function'
                        ? wmC.getContextMenu(kind === 'npc_menu' ? 'npc' : 'interactive')
                        : null;
                    const kids = menu && menu.actionsContainer
                        && typeof menu.actionsContainer.getChildren === 'function'
                        ? menu.actionsContainer.getChildren() : null;
                    const action = kids ? kids[idx == null ? 0 : idx] : null;
                    return action ? (action.rootElement || action) : null;
                }
                if (kind === 'trade_validate') {
                    const tw = _agentOpenWindowObject('tradeWithNPC');
                    const vbtn = tw && typeof tw.getValidateBtn === 'function'
                        ? tw.getValidateBtn() : null;
                    return vbtn ? (vbtn.rootElement || vbtn) : null;
                }
                if (kind === 'trade_slot') {
                    const iw = _agentOpenWindowObject('tradeWithPlayerAndNPCInventory');
                    const islot = iw && typeof iw.getStorageFirstSlotForTuto === 'function'
                        ? iw.getStorageFirstSlotForTuto() : null;
                    return islot ? (islot.rootElement || islot) : null;
                }
                if (kind === 'craft_recipe' || kind === 'craft_merge') {
                    const cw = _agentOpenWindowObject('crafting');
                    let cbtn = null;
                    if (cw && kind === 'craft_recipe') {
                        const recipe = typeof cw.getFirstRecipe === 'function'
                            ? cw.getFirstRecipe() : null;
                        cbtn = recipe && recipe.craftButton;
                    } else if (cw && typeof cw.getMergeBtn === 'function') {
                        cbtn = cw.getMergeBtn();
                    }
                    return cbtn ? (cbtn.rootElement || cbtn) : null;
                }
                if (kind === 'craft_slot') {
                    let invName = null;
                    try {
                        invName = window.gui.playerData.jobs.getCorrectCraftingInventory();
                    } catch (eInv) { invName = null; }
                    const cinv = invName ? _agentOpenWindowObject(invName) : null;
                    const cslot = cinv && typeof cinv.getStorageFirstSlotForTuto === 'function'
                        ? cinv.getStorageFirstSlotForTuto() : null;
                    return cslot ? (cslot.rootElement || cslot) : null;
                }
                if (kind === 'shop_category' || kind === 'shop_item') {
                    const sw = _agentOpenWindowObject('bidHouseShop');
                    let sdom = null;
                    if (sw) {
                        if (kind === 'shop_category') {
                            sdom = typeof sw.getCategoryDom === 'function'
                                ? sw.getCategoryDom(idx == null ? 0 : idx) : null;
                        } else {
                            sdom = typeof sw.getItemInSaleDom === 'function'
                                ? sw.getItemInSaleDom(idx == null ? 0 : idx) : null;
                        }
                    }
                    return sdom ? (sdom.rootElement || sdom) : null;
                }
                if (kind === 'sell_info') {
                    const sew = _agentOpenWindowObject('tradeStorage');
                    const ibtn = sew && sew.infoButton;
                    return ibtn ? (ibtn.rootElement || ibtn) : null;
                }
                if (kind === 'bestiary_monster' || kind === 'bestiary_drop') {
                    let grimoireW = null;
                    try {
                        const wmB = _agentWindowManager();
                        grimoireW = wmB && typeof wmB.getWindow === 'function'
                            ? wmB.getWindow('grimoire') : null;
                    } catch (eGw) { grimoireW = null; }
                    const btab = grimoireW && grimoireW.tabs && grimoireW.tabs.tabsMap
                        ? grimoireW.tabs.tabsMap.bestiary : null;
                    const btarget = btab && btab.target;
                    let monster = null;
                    if (btarget && typeof btarget.getMonsterWithDrop === 'function') {
                        monster = idx != null ? btarget.getMonsterWithDrop(idx)
                            : btarget.getMonsterWithDrop();
                        if (!monster) monster = btarget.getMonsterWithDrop();
                    }
                    if (!monster) return null;
                    if (kind === 'bestiary_monster') {
                        return monster.rootElement || monster;
                    }
                    const drop = typeof btarget.getDropDomFromMonster === 'function'
                        ? btarget.getDropDomFromMonster(monster) : null;
                    return drop ? (drop.rootElement || drop) : null;
                }
                if (kind === 'spell_upgrade_confirm') {
                    const wm = _agentWindowManager();
                    const grimoire = wm && typeof wm.getWindow === 'function'
                        ? wm.getWindow('grimoire') : null;
                    const tab = grimoire && grimoire.tabs && grimoire.tabs.tabsMap
                        && grimoire.tabs.tabsMap.spells;
                    const book = tab && tab.target && tab.target.spellBook;
                    const button = book && book.confirmButton;
                    return button ? (button.rootElement || button) : null;
                }
                if (name === 'spell_plus') {
                    // The upgrade step highlights the spell book and waits for a
                    // spell's "+" press to reveal the confirm button. The first
                    // visible, enabled plus in the spell table is that press; the
                    // DOM class is the fallback when the table object is rebuilt.
                    const wm2 = _agentWindowManager();
                    const gr2 = wm2 && typeof wm2.getWindow === 'function'
                        ? wm2.getWindow('grimoire') : null;
                    const tab2 = gr2 && gr2.tabs && gr2.tabs.tabsMap
                        && gr2.tabs.tabsMap.spells;
                    const book2 = tab2 && tab2.target && tab2.target.spellBook;
                    const table = book2 && book2.table;
                    let pick = null;
                    try {
                        for (const sid in (book2 && book2.spellMap) || {}) {
                            if (!Object.prototype.hasOwnProperty.call(book2.spellMap, sid)) continue;
                            const cell = table && typeof table.getCell === 'function'
                                ? table.getCell(sid, 'rank') : null;
                            const btn = cell && cell.plusBtn;
                            if (!btn) continue;
                            if (btn._enable === false) continue;
                            try { if (btn.isVisible && !btn.isVisible()) continue; } catch (eVis) {}
                            const bel = btn.rootElement || btn;
                            const br = bel && bel.getBoundingClientRect
                                ? bel.getBoundingClientRect() : null;
                            if (!br || !br.width || !br.height) continue;
                            pick = bel;
                            break;
                        }
                    } catch (ePlus) { pick = null; }
                    if (!pick && typeof document !== 'undefined') {
                        const plusNodes = document.querySelectorAll('.addSignButton');
                        for (let pi = 0; pi < plusNodes.length; pi++) {
                            const pel = plusNodes[pi];
                            if (!pel || (pel.className || '').toString().indexOf('disabled') !== -1) continue;
                            const pr = pel.getBoundingClientRect ? pel.getBoundingClientRect() : null;
                            if (!pr || !pr.width || !pr.height) continue;
                            pick = pel;
                            break;
                        }
                    }
                    return pick;
                }
            } catch (e) {}
            return null;
        };
        // The client's own tap path. Not a shortcut into the window manager: this
        // is the event sequence a finger produces on a wui button.
        const _agentUiTap = function(el) {
            const r = el.getBoundingClientRect();
            const o = { clientX: Math.round(r.left + r.width / 2),
                      clientY: Math.round(r.top + r.height / 2),
                      bubbles: true, cancelable: true, view: window };
            el.dispatchEvent(new PointerEvent('pointerdown', o));
            el.dispatchEvent(new PointerEvent('pointerup', o));
            el.dispatchEvent(new MouseEvent('mousedown', o));
            el.dispatchEvent(new MouseEvent('mouseup', o));
            el.dispatchEvent(new MouseEvent('click', o));
            if (typeof el.click === 'function') el.click();
        };
        // A finger drag: press on the source, move in steps (wui's drag manager
        // arms on dom.touchstart and starts on the first move past its
        // sensitivity), release over the destination. The moves and the release
        // go to wBody's root element, the same surface `_agentUiTap` presses: wui
        // converts a held left-button move and release there into
        // dom.touchmove/dom.touchend, which is what the manager listens for. The
        // drop target is resolved by the client from the release *coordinates*
        // (document.elementFromPoint inside the manager), so the destination is
        // carried in clientX/clientY rather than by the event target.
        const _agentUiDrag = function(src, dst) {
            const rs = src.getBoundingClientRect();
            const rd = dst.getBoundingClientRect();
            const sx = Math.round(rs.left + rs.width / 2);
            const sy = Math.round(rs.top + rs.height / 2);
            const dx = Math.round(rd.left + rd.width / 2);
            const dy = Math.round(rd.top + rd.height / 2);
            let body = null;
            try {
                body = window.gui && window.gui.wBody && window.gui.wBody.rootElement;
            } catch (eBody) { body = null; }
            const surface = body || document;
            const fire = function(el, type, x, y, buttons) {
                const o = { clientX: x, clientY: y, screenX: x, screenY: y,
                          button: 0, buttons: buttons, bubbles: true,
                          cancelable: true, view: window };
                const ev = (type.indexOf('pointer') === 0
                          && typeof PointerEvent !== 'undefined')
                    ? new PointerEvent(type, o) : new MouseEvent(type, o);
                el.dispatchEvent(ev);
            };
            fire(src, 'pointerdown', sx, sy, 1);
            fire(src, 'mousedown', sx, sy, 1);
            const steps = 6;
            for (let s = 1; s <= steps; s++) {
                const x = Math.round(sx + (dx - sx) * s / steps);
                const y = Math.round(sy + (dy - sy) * s / steps);
                fire(surface, 'pointermove', x, y, 1);
                fire(surface, 'mousemove', x, y, 1);
            }
            fire(surface, 'pointerup', dx, dy, 0);
            fire(surface, 'mouseup', dx, dy, 0);
            return { from: [sx, sy], to: [dx, dy], steps: steps,
                     surface: body ? 'wBody' : 'document' };
        };

        const _agentHandlers = {
            'safe.stop': function(args) {
                const stopped = { auto_fight: false, follow: false };
                try {
                    if (window.__FarmBot && window.__FarmBot.enabled) {
                        window.__FarmBot.setEnabled(false);
                        stopped.auto_fight = true;
                    }
                } catch(e){}
                try { _activeDirectives = {}; stopped.follow = true; } catch(e){}
                return _agentResult(true, { stopped: stopped, reason: (args && args.reason) || null });
            },
            'farm.start': function(args) {
                let started = false;
                let s = null;
                let harvest = null;
                // A named mob is a focus order. Find a group containing it
                // before enabling anything: with no match on this map, enabling
                // the generic bot would farm unrelated groups, which is exactly
                // what "farm bouftou" must not do. The caller can travel/explore
                // and ask again.
                const wanted = args && args.monster ? parseInt(args.monster, 10) : null;
                let targetGroupId = null;
                if (wanted) {
                    const hunt = _findMonsterGroup(wanted);
                    const targetGroup = hunt.group;
                    if (!targetGroup) {
                        // "not on this map" is only useful if the answer says what *was* on the
                        // map: a wrong generic id in the goal, a map whose groups hold another
                        // monster, and a map whose groups enumerate no members at all are three
                        // different repairs (KNOWN_GAPS G7).
                        return _agentResult(false, {
                            auto_fight: !!(window.__FarmBot && window.__FarmBot.enabled),
                            requested: args || null,
                            groups_seen: hunt.groups,
                            monsters_here: hunt.monsters,
                            actor_path: hunt.path,
                            note: 'target monster ' + wanted + ' is not on this map'
                        }, 'target monster ' + wanted + ' is not on this map'
                            + ' (' + hunt.groups + ' groups, here: '
                            + (hunt.monsters.length ? hunt.monsters.join(',') : 'none')
                            + ', actors: ' + hunt.path + ')');
                    }
                    // The actor is constructed with `actorId`; `contextualId` and
                    // `id` do not exist on it, and an undefined group id is a
                    // request the server cannot answer.
                    targetGroupId = targetGroup.actorId != null ? targetGroup.actorId
                        : (targetGroup.contextualId != null ? targetGroup.contextualId
                        : targetGroup.id);
                }
                try {
                    if (window.__FarmBot) {
                        // Idempotent: a scheduler that re-issues farm.start must
                        // not wipe kills/kamas every cycle. A fresh session is
                        // explicit (restart) or implicit when the bot was off.
                        const restart = !!(args && args.restart);
                        if (!window.__FarmBot.enabled || restart) {
                            window.__FarmBot.resetSession();
                        }
                        window.__FarmBot.setEnabled(true);
                        started = !!window.__FarmBot.enabled;
                        s = window.__FarmBot.sessionSummary();
                    }
                } catch(e){}
                if (targetGroupId != null) {
                    // Start the focused fight; fight.join also arms the bot.
                    return _agentHandlers['fight.join']({ group_id: targetGroupId,
                        __action_id: args && args.__action_id || null });
                }
                // Harvesting is `InteractiveUseRequestMessage {elemId,
                // skillInstanceUid}` -- captured 2026-10-22 while gathering. If the
                // agent asked for a resource, take the nearest interactive element
                // on this map; walking to it is still the client's job.
                if (started && args && args.resource) {
                    const list = _interactives();
                    let target = null;
                    for (let i = 0; i < list.length; i++) {
                        if (list[i].skillInstanceUid != null) { target = list[i]; break; }
                    }
                    if (target) {
                        const r = _cmSend('InteractiveUseRequestMessage',
                            { elemId: target.elemId, skillInstanceUid: target.skillInstanceUid });
                        harvest = r.ok
                            ? { elem_id: target.elemId, skill_instance_uid: target.skillInstanceUid, cell: target.cell }
                            : { error: r.error };
                    } else {
                        harvest = { error: 'no interactive element on this map',
                                    candidates: list.length };
                    }
                }
                return _agentResult(started, {
                    auto_fight: started,
                    // With no monster or resource named, this only arms the
                    // auto-fighter; engaging groups is the caller's loop
                    // (measured: the character idled beside three groups).
                    armed_only: !(args && args.resource),
                    harvest: harvest,
                    requested: args || null,
                    session: s,
                    // Flat copies: this is the shape the learning contract reads
                    // (planning/outcome.py -> data.kills / data.drops / ...).
                    kills: s ? s.kills : null,
                    drops: s ? s.drop_count : null,
                    minutes: s ? s.minutes : null,
                    kamas: s ? s.kamas : null,
                    xp: s ? s.xp : null,
                    note: 'auto-fight enabled; harvest fires on the nearest interactive element when a resource is requested'
                }, started ? null : 'FarmBot unavailable');
            },
            'farm.stop': function() {
                let s = null;
                try {
                    if (window.__FarmBot) {
                        window.__FarmBot.setEnabled(false);
                        s = window.__FarmBot.sessionSummary();
                    }
                } catch(e){}
                return _agentResult(true, {
                    auto_fight: false,
                    session: s,
                    kills: s ? s.kills : null,
                    drops: s ? s.drop_count : null,
                    minutes: s ? s.minutes : null,
                    kamas: s ? s.kamas : null,
                    xp: s ? s.xp : null
                });
            },
            // Attack a monster group, using the client's own sequence.
            //
            // The bundle does exactly this (see the handler that sends
            // GameRolePlayAttackMonsterRequestMessage): look the group up in
            // actorManager.actors by its contextual id, walk to its cell if we are not
            // already there, then send the request. The previous version clicked a DOM
            // selector (`.join-fight`) that almost certainly does not exist in this
            // client, which is why it returned ok and nothing happened.
            'fight.join': function(args) {
                const pdF = (window.gui && window.gui.playerData) || null;
                const fmF = (window.gui && window.gui.fightManager) || null;
                let managerFight = false;
                try { managerFight = !!(fmF && fmF.isInFight && fmF.isInFight()); } catch (e) {}
                if (!!(pdF && pdF.isFighting) || managerFight) {
                    if (window.__FarmBot) window.__FarmBot.setEnabled(true);
                    // Report the latch, not the object: the controller uses this
                    // answer to decide whether it still has to arm the page.
                    return _agentResult(true, { in_fight: true,
                        auto_fight: !!(window.__FarmBot && window.__FarmBot.enabled) });
                }
                const lifeF = _agentLife();
                if (!lifeF.alive) {
                    return _agentResult(false, { life: lifeF.life, max: lifeF.max,
                        life_state: lifeF.state },
                        'the character is dead (life ' + lifeF.life + '); '
                        + 'revive before fighting');
                }
                const am = window.actorManager
                    || (window.isoEngine && window.isoEngine.actorManager) || null;
                const iso = window.isoEngine || null;
                const actors = am ? am.actors : null;
                if (!actors) return _agentResult(false, null, 'actorManager unavailable');
                const want = parseInt(args && args.group_id, 10) || null;
                // The planner names a monster, not a group: an objective says "fight
                // monster 447", and only the client knows which group contains it. The
                // contract used to declare `target` while the planner sent `monster` and
                // this handler read `group_id` - three names with no overlap, so a fight
                // objective was rejected by the schema before it reached the game.
                const wantMonster = parseInt(args && args.monster, 10) || null;
                let pick = want ? (actors[want] || null) : null;
                let pickKey = pick ? want : null;
                if (!pick) {
                    // The same search the named-mob branch of `farm.start` runs, so a group that
                    // one of them can find cannot be invisible to the other.
                    const found = _findMonsterGroup(wantMonster);
                    pick = found.group;
                    pickKey = found.key;
                    if (!pick && wantMonster) {
                        const where = found.groups
                            ? (found.monsters.length ? 'here: ' + found.monsters.join(',')
                                : found.groups + ' groups, no member id read')
                            : 'no monster groups on this map';
                        return _agentResult(false, { wanted_monster: wantMonster,
                            groups_seen: found.groups, monsters_here: found.monsters,
                            actor_path: found.path },
                            'no group on this map contains monster ' + wantMonster
                            + ' (' + where + ')');
                    }
                }
                if (!pick) return _agentResult(false, { map_id: (window.gui && window.gui.playerData
                        && window.gui.playerData.position && window.gui.playerData.position.mapId) },
                    'no monster group on this map');
                // Actors are keyed by contextual id and carry it as `actorId`;
                // `contextualId`/`id` are undefined (the NPC reader had the same
                // defect). Fall back to the map key, which is that same id.
                let gid = pick.actorId != null ? pick.actorId
                    : (pick.contextualId != null ? pick.contextualId
                    : (pick.id != null ? pick.id : Number(pickKey)));
                if (gid == null || isNaN(Number(gid))) {
                    return _agentResult(false, { cell: pick.cellId != null ? pick.cellId
                            : (pick.position && pick.position.cell) },
                        'monster group actor has no contextual id');
                }
                gid = Number(gid);
                const cell = pick.cellId != null ? pick.cellId : (pick.position && pick.position.cell);
                const ua = am.userActor;
                const attack = function () {
                    const result = _cmSend('GameRolePlayAttackMonsterRequestMessage', { monsterGroupId: gid });
                    if (result.ok && window.__FarmBot) window.__FarmBot.setEnabled(true);
                    return result;
                };
                if (ua && ua.cellId === cell) {
                    const r0 = attack();
                    window.__agentLastFight = { action_id: args && args.__action_id || null, at: Date.now(), stage: r0.ok ? 'attacked' : 'attack_failed',
                        group_id: gid, cell: cell, error: r0.ok ? null : String(r0.error || '') };
                    return _agentResult(r0.ok, { group_id: gid, cell: cell, via: 'attacked',
                        auto_fight: r0.ok && !!window.__FarmBot }, r0.ok ? null : r0.error);
                }
                if (!iso || typeof iso._movePlayerOnMap !== 'function') {
                    window.__agentLastFight = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'cannot_reach',
                        group_id: gid, cell: cell };
                    return _agentResult(false, { group_id: gid, cell: cell },
                        'the group is not on my cell and I cannot walk there');
                }
                try {
                    window.__agentLastFight = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'walk_then_attack',
                        group_id: gid, cell: cell };
                    const joinWalk = _agentWalkCell(cell, false, function (err) {
                        if (err) {
                            window.__agentLastFight = {
                                action_id: args && args.__action_id || null,
                                at: Date.now(), stage: 'walk_failed', group_id: gid,
                                cell: cell, error: String(err)
                            };
                            return;
                        }
                        const result = attack();
                        window.__agentLastFight = { action_id: args && args.__action_id || null, at: Date.now(),
                            stage: result.ok ? 'attacked' : 'attack_failed',
                            group_id: gid, cell: cell,
                            error: result.ok ? null : String(result.error || '') };
                    });
                    if (joinWalk === 'no_path' || joinWalk === 'unavailable') {
                        // No walk was issued, so the attack callback will never
                        // fire: answering ok here left the caller believing a
                        // fight was starting. nav.goto refuses the same null.
                        window.__agentLastFight = {
                            action_id: args && args.__action_id || null,
                            at: Date.now(), stage: 'no_path',
                            group_id: gid, cell: cell
                        };
                        return _agentResult(false, { group_id: gid, cell: cell },
                            'no path to the monster group cell ' + cell);
                    }
                    return _agentResult(true, { group_id: gid, cell: cell, via: 'walk then attack' });
                } catch (e) {
                    window.__agentLastFight = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'walk_failed',
                        group_id: gid, cell: cell, error: String(e) };
                    return _agentResult(false, { group_id: gid, cell: cell }, 'walk failed: ' + e);
                }
            },
            'fight.pass': function() {
                // Passing a turn that does not exist reported ok measured live:
                // outside a fight the commander still answered status ok and the
                // only record was executed_at. Refuse on the fight latches the
                // same way fight.join reads them, and propagate a commander
                // refusal instead of wrapping it in success.
                const pdP = (window.gui && window.gui.playerData) || null;
                const fmP = (window.gui && window.gui.fightManager) || null;
                let inFightP = false;
                try {
                    inFightP = !!(pdP && pdP.isFighting)
                        || !!(fmP && fmP.isInFight && fmP.isInFight());
                } catch (eP) {}
                if (!inFightP) {
                    return _agentResult(false, { in_fight: false },
                        'fight.pass outside a fight: there is no turn to pass');
                }
                const passRes = _agentCommander('PASS_TURN');
                const passOk = !!(passRes && passRes.status === 'ok');
                return _agentResult(passOk, passRes,
                    passOk ? null : 'the fight commander refused PASS_TURN');
            },
            'fight.state': function() {
                const gui = window.gui || {};
                const fm = gui.fightManager || null;
                const pd = gui.playerData || null;
                const am = window.actorManager
                    || (window.isoEngine && window.isoEngine.actorManager) || null;
                if (!fm || !pd || !am) {
                    return _agentResult(false, null, 'combat managers unavailable');
                }
                // Capture every fight message at the processing choke point:
                // processFightSequenceMessage is where each stacked or single
                // message is applied (bundle-verified), so wrapping it once
                // per fightManager captures casts and damage in order even
                // when emit names or stack transience defeat the taps above.
                try {
                    if (!fm.__agentTapWrapped && typeof fm.processFightSequenceMessage === 'function') {
                        const origPFSM = fm.processFightSequenceMessage;
                        fm.processFightSequenceMessage = function() {
                            try {
                                const row = _agentBattleRow(arguments[0]);
                                if (row && row.at_action != null && /^GameActionFight/.test(row.type)) {
                                    const ring = window.__agentBattleRing || (window.__agentBattleRing = []);
                                    const sigs = window.__agentBattleSigs || (window.__agentBattleSigs = {});
                                    const sig = [row.type, row.at_action, row.source, row.target,
                                                 row.spell, row.loss, row.value, row.delta, row.amount].join('|');
                                    if (!sigs[sig]) {
                                        sigs[sig] = 1;
                                        ring.push(row);
                                        if (ring.length > 900) ring.splice(0, ring.length - 800);
                                    }
                                }
                            } catch (eTap) {}
                            return origPFSM.apply(fm, arguments);
                        };
                        fm.__agentTapWrapped = true;
                    }
                } catch (eWrap) {}
                const num = function(value) {
                    if (value === null || value === undefined || value === '') return null;
                    const parsed = Number(value);
                    return isFinite(parsed) ? parsed : null;
                };
                const text = function(value) {
                    return typeof value === 'string' && value ? value : null;
                };
                const effects = function(list) {
                    const out = [];
                    if (!list || !list.length) return out;
                    for (let i = 0; i < list.length; i++) {
                        const effect = list[i] || {};
                        const params = [];
                        for (let p = 1; p <= 3; p++) {
                            const param = num(effect['param' + p]);
                            if (param !== null) params.push(param);
                        }
                        out.push({
                            effect_id: num(effect.effectId),
                            dice_num: num(effect.diceNum),
                            dice_side: num(effect.diceSide),
                            value: num(effect.value),
                            element_id: num(effect.elementId),
                            target_id: num(effect.targetId),
                            duration: num(effect.duration),
                            delay: num(effect.delay),
                            random: effect.random == null ? null : !!effect.random,
                            params: params
                        });
                    }
                    return out;
                };

                // Spell level data is static: the same spell at the same level has the
                // same cost, ranges and effects for every fighter and every turn. A
                // five-fighter fight was re-parsing every effect of every spell on each
                // `fight.state` call. Cache the finished fact object by spell id and
                // level; the object is output-only and never mutated by the caller.
                // A level-up changes `spell.level`, so it gets a new key; the cap only
                // exists so a long session cannot grow this without bound.
                let spellFactsCache = window.__agentSpellFactsCache;
                if (!spellFactsCache) {
                    spellFactsCache = window.__agentSpellFactsCache = { facts: {}, n: 0 };
                }
                const fighterSpellFacts = function(spell, spellId) {
                    if (!spell) return { id: num(spellId) };
                    const spellNum = num(spellId) !== null ? num(spellId) : num(spell.id);
                    const spellLevel = num(spell.level);
                    const key = (spellNum !== null && spellLevel !== null)
                        ? spellNum + ':' + spellLevel : null;
                    if (key !== null
                        && Object.prototype.hasOwnProperty.call(spellFactsCache.facts, key)) {
                        return spellFactsCache.facts[key];
                    }
                    const level = spell.spellLevel || null;
                    let ap = num(level && level.apCost);
                    if (ap === null) ap = num(spell.apCost);
                    let name = null;
                    try { name = text(spell.name); } catch (e) {}
                    if (!name && level) name = text(level.name);
                    if (!name) {
                        try { name = text(spell.getName && spell.getName()); } catch (e) {}
                    }
                    let facts = {
                        id: spellNum,
                        name: name,
                        level: spellLevel,
                        ap_cost: ap,
                        min_range: num(level && level.minRange),
                        range: num(level && level.range),
                        cast_in_line: !!(level && level.castInLine),
                        cast_in_diagonal: !!(level && level.castInDiagonal),
                        requires_los: !!(level && level.castTestLos),
                        max_cast_per_turn: num(level && level.maxCastPerTurn),
                        max_cast_per_target: num(level && level.maxCastPerTarget),
                        min_cast_interval: num(level && level.minCastInterval),
                        critical_hit_probability: num(level && level.criticalHitProbability),
                        effects: effects(level && level.effects),
                        critical_effects: effects(level && level.criticalEffect)
                    };
                    if (key !== null) {
                        if (spellFactsCache.n >= 2048) {
                            spellFactsCache.facts = {};
                            spellFactsCache.n = 0;
                        }
                        spellFactsCache.facts[key] = facts;
                        spellFactsCache.n += 1;
                    }
                    return facts;
                };
                const chars = pd.characters || {};
                const base = pd.characterBaseInformations || {};
                let myId = num(chars.controlledCharacterId);
                if (myId === null) myId = num(base.id);
                if (myId === null && am.userActor) myId = num(am.userActor.actorId);
                let inFight = false;
                try { inFight = !!(pd.isFighting || (fm.isInFight && fm.isInFight())); } catch (e) {}

                const state = {
                    available: true,
                    in_fight: inFight,
                    in_preparation: false,
                    fight_id: num(fm.fightId),
                    fight_state: num(fm.fightState),
                    round: typeof fm.getTurnCount === 'function' ? num(fm.getTurnCount()) : null,
                    current_fighter_id: num(fm.currentFighterId) || null,
                    is_my_turn: false,
                    turn_started_ms_ago: null,
                    my_id: myId,
                    character_id: num(base.id),
                    my_cell: null,
                    map_id: num(pd.position && pd.position.mapId),
                    cells: [],
                    my_stats: null,
                    fighters: [],
                    spells: []
                };
                // The cell flags are what make the board solvable instead of a picture.
                // Bit 0 is walkable, bit 1 is line of sight, and fight-mode walkability
                // is (l & 5) === 1 in the client's own isWalkable(). Read them here so
                // the planner does not need a second call, a map cache, or a guess.
                try {
                    const map = window.isoEngine && window.isoEngine.mapRenderer
                        && window.isoEngine.mapRenderer.map;
                    const mapCells = map && map.cells;
                    if (mapCells && mapCells.length) {
                        // Cell flags are static for a map. Converting 560 cells
                        // through num() on every fight decision was repeat work;
                        // cache by the renderer map object and hand out a copy
                        // (the caller owns and may mutate state.cells).
                        let cellsCache = window.__agentCellsCache;
                        if (!cellsCache || cellsCache.map !== map
                            || cellsCache.len !== mapCells.length) {
                            const flags = [];
                            for (let ci = 0; ci < mapCells.length; ci++) {
                                flags.push(num(mapCells[ci] && mapCells[ci].l));
                            }
                            cellsCache = window.__agentCellsCache = {
                                map: map, len: mapCells.length, flags: flags };
                        }
                        state.cells = cellsCache.flags.slice();
                    }
                } catch (e) {}
                try {
                    state.in_preparation = !!(fm.isInFightPreparation
                        && fm.isInFightPreparation());
                } catch (e) {}
                let current = num(fm.currentFighterId);
                state.is_my_turn = current !== null && myId !== null && current === myId;
                const turnStarted = num(fm.turnStartTime);
                if (turnStarted !== null && turnStarted > 0) {
                    state.turn_started_ms_ago = Math.max(0, Date.now() - turnStarted);
                }
                if (myId !== null) {
                    try {
                        const mine = am.getActor ? am.getActor(myId) : null;
                        state.my_cell = mine && mine.cellId != null
                            ? num(mine.cellId)
                            : (pd.position && pd.position.cell != null
                                ? num(pd.position.cell) : null);
                    } catch (e) {}
                }

                if (inFight) {
                    const seen = {};
                    const ids = [];
                    const addId = function(id) {
                        let value = num(id);
                        if (value === null || seen[value]) return;
                        seen[value] = true;
                        ids.push(value);
                    };
                    try {
                        const actorIds = (typeof am.getActorsIDList === 'function')
                            ? am.getActorsIDList() : [];
                        for (let i = 0; i < actorIds.length; i++) addId(actorIds[i]);
                    } catch (e) {}
                    try {
                        const fighterIds = fm._fighters ? Object.keys(fm._fighters) : [];
                        for (let j = 0; j < fighterIds.length; j++) addId(fighterIds[j]);
                    } catch (e) {}

                    for (let k = 0; k < ids.length; k++) {
                        let id = ids[k];
                        let actor = null;
                        let fighter = null;
                        try { actor = am.getActor ? am.getActor(id) : null; } catch (e) {}
                        try { fighter = fm.getFighter ? fm.getFighter(id) : null; } catch (e) {}
                        if (!actor && !fighter) continue;
                        const data = (fighter && fighter.data) || (actor && actor.data) || {};
                        const stats = data.stats || {};
                        // One sample per team of the keys this build really puts on each of
                        // the three objects a fighter is made of. The stats maxima are now
                        // read by name below, and this row is what proves that the bundle's
                        // schema is the live one. The other two answer what is still unproven:
                        // `creature_generic_id` came back null on all 11 fighters of the
                        // recorded fight and `enemy_spells_missing` fired 290 times, so the
                        // monster-identity and enemy-offence features the model wants have no
                        // known source yet -- looking is cheaper than guessing (G25).
                        // Cached per fight and per bag, so a long fight does not repeat it.
                        const sampleFightKeys = function (storeName, bag) {
                            let cache = window[storeName];
                            if (!cache || cache.fight !== state.fight_id) {
                                cache = window[storeName] =
                                    {fight: state.fight_id, me: null, enemy: null};
                            }
                            const slot = (myId !== null && id === myId) ? 'me' : 'enemy';
                            if (!cache[slot]) {
                                try { cache[slot] = Object.keys(bag || {}).slice(0, 60); }
                                catch (e) { cache[slot] = []; }
                            }
                            return {me: cache.me, enemy: cache.enemy};
                        };
                        state.stat_keys = sampleFightKeys('__agentFightStatKeys', stats);
                        state.data_keys = sampleFightKeys('__agentFightDataKeys', data);
                        state.fighter_keys = sampleFightKeys('__agentFightObjectKeys', fighter);
                        let rawSpellList = [];
                        try {
                            if (Array.isArray(data.spells)) rawSpellList = data.spells;
                            else if (data.spells && typeof data.spells === 'object') rawSpellList = Object.keys(data.spells);
                            if (!rawSpellList.length && data.spellIds) {
                                rawSpellList = Array.isArray(data.spellIds)
                                    ? data.spellIds : Object.keys(data.spellIds);
                            }
                        } catch (e) {}
                        let spellMap = {};
                        try { spellMap = (fighter && fighter.spells) || {}; } catch (e) {}
                        const spellIds = [];
                        const seenSpells = {};
                        const addSpell = function(value) {
                            let sid = num(value);
                            if (sid === null || seenSpells[sid]) return;
                            seenSpells[sid] = true;
                            spellIds.push(sid);
                        };
                        for (let sl = 0; sl < rawSpellList.length; sl++) addSpell(rawSpellList[sl]);
                        for (const sm in spellMap) {
                            if (Object.prototype.hasOwnProperty.call(spellMap, sm)) addSpell(sm);
                        }
                        const fighterSpells = [];
                        for (let ei = 0; ei < spellIds.length; ei++) {
                            fighterSpells.push(fighterSpellFacts(spellMap[spellIds[ei]], spellIds[ei]));
                        }
                        let onTeam = false;
                        try { onTeam = !!fm.isFighterOnUsersTeam(id); } catch (e) {}
                        let cell = actor && actor.cellId != null ? num(actor.cellId) : null;
                        if (cell === null && data.disposition && data.disposition.cellId != null) {
                            cell = num(data.disposition.cellId);
                        }
                        const states = [];
                        try {
                            const rawStates = (fighter && fighter.states) || [];
                            for (let s = 0; s < rawStates.length && states.length < 32; s++) {
                                if (typeof rawStates[s] === 'number'
                                    || typeof rawStates[s] === 'string') {
                                    states.push(rawStates[s]);
                                }
                            }
                        } catch (e) {}
                        state.fighters.push({
                            id: id,
                            cell: cell,
                            team: onTeam ? 'player' : 'enemy',
                            team_id: num(data.teamId),
                            is_me: myId !== null && id === myId,
                            alive: data.alive !== false && !(actor && actor.isDead),
                            // `stats` is the fighter stats bag, whose schema in this build is
                            // (lifePoints, effectiveMaxLifePoints, actionPoints,
                            // maxActionPoints, movementPoints, maxMovementPoints, initiative,
                            // shieldPoints, summoner) -- one object for every fighter, so the
                            // enemy maxima need no separate discovery. The names below used to
                            // be the *characteristics* sheet's (`maxLifePoints`,
                            // `actionPointsCurrent`), which is a different bag; reading them
                            // off a fighter yielded null on all 445 recorded enemy slots and
                            // all 156 of our own, so the brain refused every live board
                            // (KNOWN_GAPS G25). The sheet names that really exist are kept as
                            // fallbacks; `actionPointsMax` and `movementPointsMax` were never
                            // names this client has at all, and the bundle-name guard in
                            // tools/test_fight_state_fields.js keeps that from creeping back.
                            hp: num(stats.lifePoints),
                            max_hp: num(stats.effectiveMaxLifePoints != null
                                ? stats.effectiveMaxLifePoints : stats.maxLifePoints),
                            ap: num(stats.actionPoints != null
                                ? stats.actionPoints : stats.actionPointsCurrent),
                            max_ap: num(stats.maxActionPoints),
                            mp: num(stats.movementPoints != null
                                ? stats.movementPoints : stats.movementPointsCurrent),
                            max_mp: num(stats.maxMovementPoints),
                            initiative: num(stats.initiative),
                            shield: num(stats.shieldPoints),
                            level: num(fighter && fighter.level) !== null
                                ? num(fighter.level) : num(data.level),
                            name: text(fighter && fighter.name) || text(data.name),
                            creature_generic_id: num(
                                fighter && fighter.creatureGenericId != null
                                    ? fighter.creatureGenericId
                                    : (actor && actor.creatureGenericId != null
                                        ? actor.creatureGenericId
                                        : data.creatureGenericId)),
                            summoner_id: num(stats.summoner),
                            is_monster: !!(fighter && fighter.isMonster && fighter.isMonster()),
                            is_summon: !!(fighter && fighter.isSummon && fighter.isSummon()),
                            is_companion: !!(fighter && fighter.isCompanion
                                && fighter.isCompanion()),
                            is_boss: !!(fighter && fighter.isBoss),
                            buffs: fighter && fighter.buffs ? fighter.buffs.length : 0,
                            states: states,
                            resist_percent: {
                                neutral: num(stats.neutralElementResistPercent),
                                earth: num(stats.earthElementResistPercent),
                                fire: num(stats.fireElementResistPercent),
                                water: num(stats.waterElementResistPercent),
                                air: num(stats.airElementResistPercent)
                            },
                            resist_fixed: {
                                neutral: num(stats.neutralElementReduction),
                                earth: num(stats.earthElementReduction),
                                fire: num(stats.fireElementReduction),
                                water: num(stats.waterElementReduction),
                                air: num(stats.airElementReduction)
                            },
                            critical_resistance: num(stats.criticalDamageReduction),
                            permanent_damage_percent: num(stats.permanentDamagePercent),
                            ap_dodge: num(stats.dodgePALostProbability),
                            mp_dodge: num(stats.dodgePMLostProbability),
                            tackle_block: num(stats.tackleBlock),
                            tackle_evade: num(stats.tackleEvade),
                            spell_ids: spellIds,
                            spells: fighterSpells
                        });
                        if (id !== myId) {
                            for (let ri = 0; ri < spellIds.length; ri++) {
                                if (spellMap[spellIds[ri]]) continue;
                                // Read-only cache fill: the client's own spell loader.
                                try { fm.getFighterSpell(spellIds[ri], id, function() {}); } catch (e) {}
                            }
                        }
                    }
                }

                let controlled = null;
                try {
                    controlled = chars.getControlledCharacter
                        ? chars.getControlledCharacter() : (chars.mainCharacter || null);
                } catch (e) {}
                // Characteristics are CharacterBaseCharacteristic wrappers, not numbers;
                // getTotalStat() is base + equipment + bonuses, which is what the damage
                // formula consumes. Reading `.strength` alone would hand the solver an
                // object and silently poison every estimate.
                const charStat = function(name) {
                    const stat = controlled && controlled.characteristics
                        ? controlled.characteristics[name] : null;
                    if (!stat) return null;
                    try {
                        return stat.getTotalStat ? num(stat.getTotalStat()) : num(stat);
                    } catch (e) { return null; }
                };
                if (controlled) {
                    state.my_stats = {
                        strength: charStat('strength'),
                        intelligence: charStat('intelligence'),
                        chance: charStat('chance'),
                        agility: charStat('agility'),
                        wisdom: charStat('wisdom'),
                        vitality: charStat('vitality'),
                        power: charStat('damagesBonusPercent'),
                        damage: charStat('allDamagesBonus'),
                        damage_neutral: charStat('neutralDamageBonus'),
                        damage_earth: charStat('earthDamageBonus'),
                        damage_fire: charStat('fireDamageBonus'),
                        damage_water: charStat('waterDamageBonus'),
                        damage_air: charStat('airDamageBonus'),
                        critical_hit: charStat('criticalHit'),
                        damage_critical: charStat('criticalDamageBonus'),
                        heals: charStat('healBonus'),
                        range: charStat('range'),
                        action_points: charStat('actionPoints'),
                        movement_points: charStat('movementPoints'),
                        critical_resistance: charStat('criticalDamageReduction')
                    };
                }
                // Fallback only: the fighter bag now supplies every fighter's maxima, so
                // this loop exists for a build where a fighter's stats bag omits them.
                // It reads only sources already in this handler -- the character sheet, and
                // the my_stats block built above -- and only into slots that are still null.
                // Nothing here invents a value for another fighter.
                for (let fi = 0; fi < state.fighters.length; fi++) {
                    const selfFighter = state.fighters[fi];
                    if (!selfFighter || !selfFighter.is_me) continue;
                    let sheet = null;
                    try {
                        sheet = pd.characters && pd.characters.mainCharacter
                            && pd.characters.mainCharacter.characteristics;
                    } catch (e) {}
                    if (selfFighter.max_hp === null && sheet) {
                        selfFighter.max_hp = num(sheet.effectiveMaxLifePoints != null
                            ? sheet.effectiveMaxLifePoints : sheet.maxLifePoints);
                    }
                    if (state.my_stats) {
                        if (selfFighter.max_ap === null) {
                            selfFighter.max_ap = num(state.my_stats.action_points);
                        }
                        if (selfFighter.max_mp === null) {
                            selfFighter.max_mp = num(state.my_stats.movement_points);
                        }
                    }
                }
                let spellList = {};
                try {
                    spellList = (controlled && controlled.spellData
                        && controlled.spellData.getSpellListDependingOnGameMode)
                        ? controlled.spellData.getSpellListDependingOnGameMode()
                        : ((controlled && controlled.spells) || {});
                } catch (e) {}
                const prop = function(spell, name, fallback) {
                    try {
                        let value = spell.getProperty ? spell.getProperty(name) : null;
                        return value === undefined ? fallback : value;
                    } catch (e) { return fallback; }
                };
                for (const key in spellList) {
                    if (!Object.prototype.hasOwnProperty.call(spellList, key)) continue;
                    const spell = spellList[key];
                    let spellId = num(spell && spell.id);
                    if (spellId === null) spellId = num(key);
                    if (spellId === null || !spell) continue;
                    const level = spell.spellLevel || null;
                    let levelId = null;
                    try {
                        levelId = typeof spell.getSpellLevelId === 'function'
                            ? num(spell.getSpellLevelId()) : null;
                    } catch (e) {}
                    if (levelId === null && level) levelId = num(level.id);
                    let castable = false;
                    let castableError = null;
                    try {
                        castable = myId !== null && !!fm.canCastThisSpell(myId, spellId);
                    } catch (eCast) {
                        // `false` vetoes the spell for the whole turn: battle_solver
                        // drops it from every candidate set, so the AI never gets to
                        // consider it. A thrown exception is not the client refusing,
                        // and this catch used to make the two indistinguishable.
                        // `null` is "unknown"; the reader treats unknown as available.
                        // The executor re-checks with its own gate before sending, so
                        // an optimistic observation cannot spend the turn on a cast
                        // the client will refuse.
                        castable = null;
                        castableError = String((eCast && eCast.message) || eCast);
                    }
                    let name = null;
                    try { name = text(spell.getName ? spell.getName() : null); } catch (e) {}
                    let castsThisTurn = null;
                    try {
                        if (fm.spellCastCounts && fm.spellCastCounts[spellId] != null) {
                            castsThisTurn = num(fm.spellCastCounts[spellId]);
                        }
                    } catch (e) {}
                    const spellFacts = {
                        id: spellId,
                        name: name,
                        level: num(spell.level) !== null ? num(spell.level) : null,
                        spell_level_id: levelId,
                        ap_cost: num(prop(spell, 'apCost', spell.level)),
                        min_range: num(prop(spell, 'minRange')),
                        range: num(prop(spell, 'range')),
                        cast_in_line: !!prop(spell, 'castInLine', false),
                        cast_in_diagonal: !!prop(spell, 'castInDiagonal', false),
                        requires_los: !!prop(spell, 'castTestLos', false),
                        need_free_cell: !!prop(spell, 'needFreeCell', false),
                        need_taken_cell: !!prop(spell, 'needTakenCell', false),
                        max_cast_per_turn: num(prop(spell, 'maxCastPerTurn')),
                        max_cast_per_target: num(prop(spell, 'maxCastPerTarget')),
                        max_cast_per_fight: num(prop(spell, 'maxCastPerFight')),
                        min_cast_interval: num(prop(spell, 'minCastInterval')),
                        global_cooldown: num(prop(spell, 'globalCooldown')),
                        critical_hit_probability: num(prop(spell, 'criticalHitProbability')),
                        critical_failure_probability: num(prop(spell, 'criticalFailureProbability')),
                        zone_size: num(prop(spell, 'zoneSize')),
                        zone_shape: prop(spell, 'zoneShape') || null,
                        casts_this_turn: castsThisTurn,
                        castable: castable,
                        castable_error: castableError,
                        is_weapon: !!(spell.isWeapon && spell.isWeapon()),
                        effects: effects(level && level.effects),
                        critical_effects: effects(level && level.criticalEffect)
                    };
                    state.spells.push(spellFacts);
                }
                const lastActions = [];
                // The ring first, for the same reason `_battleLog` prefers it: the client
                // clears `fightMessagesStack` when a fight ends, and this block read the
                // stack directly, so `last_actions` was [] on all 333 recorded boards while
                // `battle_log` -- which reads the ring -- held up to 52 rows from the very
                // same fight. `combat/live_data.py` learns a monster's spell ids from these
                // rows and `battle_solver` needs them to recover MP, so the empty list is
                // why the monster-spell table never populated (ARCH_REASSESSMENT XII.18).
                try {
                    try { _agentHarvestStack(); } catch (eH) {}
                    const actionRing = window.__agentBattleRing || [];
                    if (actionRing.length) {
                        const ringFrom = Math.max(0, actionRing.length - 48);
                        for (let ri = ringFrom; ri < actionRing.length; ri++) {
                            const rr = actionRing[ri];
                            if (!rr) continue;
                            lastActions.push({
                                type: rr.type,
                                action_id: rr.at_action,
                                source_id: rr.source,
                                target_id: rr.target,
                                spell_id: rr.spell,
                                spell_level: rr.spell_level,
                                destination_cell: rr.destination_cell != null
                                    ? rr.destination_cell : null,
                                critical: rr.critical,
                                value: rr.value,
                                delta: rr.delta,
                                effect_id: rr.effect,
                                cell: rr.cell,
                                loss: rr.loss,
                                permanent_damages: rr.permanent_damages,
                                shield_loss: rr.shield_loss,
                                amount: rr.amount != null ? rr.amount : null,
                                key_movements: rr.key_movements != null
                                    ? rr.key_movements : null
                            });
                        }
                    }
                } catch (eRing) {}
                if (!lastActions.length) try {
                    const stack = fm.fightMessagesStack || fm._fightMessagesStack || [];
                    const start = Math.max(0, stack.length - 48);
                    for (let ai = start; ai < stack.length; ai++) {
                        let msg = stack[ai] || {};
                        if (msg.msg && typeof msg.msg === 'object') msg = msg.msg;
                        const mt = text(msg._messageType);
                        if (!mt) continue;
                        lastActions.push({
                            type: mt,
                            action_id: num(msg.actionId),
                            source_id: num(msg.sourceId),
                            target_id: num(msg.targetId),
                            spell_id: num(msg.spellId),
                            spell_level: num(msg.spellLevel),
                            destination_cell: num(msg.destinationCellId),
                            critical: num(msg.critical),
                            value: num(msg.value),
                            delta: num(msg.delta),
                            effect_id: num(msg.effectId),
                            cell: num(msg.cellId),
                            // The numbers the battle log is for. `loss` is the HP the
                            // server says the target lost; `permanentDamages` is the
                            // part that cannot be healed; `shieldLoss` is absorbed.
                            loss: num(msg.loss),
                            permanent_damages: num(msg.permanentDamages),
                            shield_loss: num(msg.shieldLoss),
                            amount: num(msg.amount),
                            key_movements: Array.isArray(msg.keyMovements)
                                ? msg.keyMovements.slice(0, 32) : null
                        });
                    }
                } catch (e) {}
                state.last_actions = lastActions;
                // The whole fight so far, from the client's own message stack: this
                // is the damage/heal/AP/MP record the game keeps, and it is the data
                // source for damage calibration and for challenge conditions.
                try { state.battle_log = _battleLog(800); } catch (eBl) { state.battle_log = []; }
                try { state.challenges = _challenges(); } catch (eCh2) { state.challenges = []; }
                try { state.spell_cast_counts = fm.spellCastCounts || {}; } catch (e) {}
                for (let la = 0; la < lastActions.length; la++) {
                    const lastAction = lastActions[la];
                    if (!lastAction.spell_id || lastAction.source_id === null
                        || lastAction.source_id === myId) continue;
                    // Load the spell descriptor the first time a monster casts it.
                    try { fm.getFighterSpell(lastAction.spell_id, lastAction.source_id,
                                             function() {}); } catch (e) {}
                }
                return _agentResult(true, state);
            },
            'nav.follow': function(args) {
                // _agentCommander's own unavailable answer is an error status;
                // wrapping it in ok reported a follow that never started.
                const followRes = _agentCommander('FOLLOW');
                const followOk = !!(followRes && followRes.status === 'ok');
                return _agentResult(followOk, followRes,
                    followOk ? null : 'the commander refused FOLLOW');
            },
            // Travel, using the client's own machinery instead of a blind protocol
            // message. The client already owns a pathfinder and a map transition:
            //
            //   isoEngine.gotoNeighbourMap(dir, cell, x, y)  walk to the border cell
            //       and send ChangeMapMessage when the walk lands
            //   isoEngine._movePlayerOnMap(cell, flag, cb)   pathfind within this map
            //   isoEngine._requestMapChange(mapId, dir)      transition animation
            //
            // Sending ChangeMapMessage by hand (what this did) asks for one edge hop
            // from wherever the character happens to stand; the server refuses it
            // unless that is the edge cell. The client's own transition walks there
            // first, so this drives that instead of reimplementing a pathfinder.
            //
            // Targets, exactly one:
            //   cell       walk to that cell on this map (a specific spot)
            //   npc_id     walk next to that NPC on this map (its cell is occupied)
            //   direction  leave by that edge (left/right/top/bottom)
            //   map_id     go to that map; adjacent maps are left by their edge,
            //              and a far map is reported with the exits of this one
            'nav.goto': function(args) {
                const iso = window.isoEngine || null;
                const a = args || {};
                const details = _agentMapDetails();
                let here = details.map_id;
                let wantMap = parseInt(a.map_id !== undefined ? a.map_id : a.mapId, 10) || null;
                let wantCell = parseInt(a.cell !== undefined ? a.cell : a.cellId, 10);
                const npcId = parseInt(a.npc_id !== undefined ? a.npc_id : a.npcId, 10) || null;
                if (isNaN(wantCell)) wantCell = null;
                // An NPC stands on its own cell, so walking there has to stop on a
                // free neighbour. `_movePlayerOnMap(cell, true, ...)` is the client's
                // form for exactly that; passing false paths onto the occupied cell.
                let stopAdjacent = false;
                let dir = String(a.direction || a.dir || '').toLowerCase().trim();
                if (dir === 'up') dir = 'top';
                if (dir === 'down') dir = 'bottom';
                if (dir && ['left', 'right', 'top', 'bottom'].indexOf(dir) < 0) {
                    return _agentResult(false, { direction: dir, exits: details.exits },
                        'direction must be one of left, right, top, bottom');
                }

                const exits = details.exits || [];
                const exitFor = function (d) {
                    for (let ei = 0; ei < exits.length; ei++) {
                        if (exits[ei].direction === d) return exits[ei];
                    }
                    return null;
                };
                const exitTo = function (m) {
                    for (let ei = 0; ei < exits.length; ei++) {
                        if (Number(exits[ei].map_id) === Number(m)) return exits[ei];
                    }
                    return null;
                };
                // Walk onto a door cell and let the client's own transition fire.
                // Standing on the door is not the same as stepping onto it: a transition
                // lands the character on the door cell, so a second "leave" from there is
                // a no-op unless the character steps off first (measured 2026-10-29).
                // Returns true when a walk was actually issued, and leaves
                // `_agentDoorStepOff` set when the route was "off the door, then back on"
                // so the caller's `via` says which of the two happened.
                let _agentDoorStepOff = false;
                const _agentWalkOntoDoor = function (cell, toMap) {
                    if (cell == null || !iso || typeof iso._movePlayerOnMap !== 'function') {
                        return false;
                    }
                    const hint = function () {
                        window.__agentDoorHint = { at: Date.now(), map: here, cell: cell };
                        try { _agentDoorHint = window.__agentDoorHint; } catch (eH) {}
                    };
                    try {
                        if (Number(cell) === Number(details.cell)) {
                            let off = _agentStepOffCell(cell, null);
                            if (off == null) return false;
                            _agentDoorStepOff = true;
                            window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'door_step_off',
                                from_map: here, to_map: toMap == null ? null : Number(toMap),
                                cell: cell, off: off };
                            hint();
                            _agentWalkCell(off, false, function () {
                                setTimeout(function () {
                                    hint();
                                    _agentWalkCell(cell, false, function () {});
                                }, 700);
                            });
                            return true;
                        }
                        hint();
                        const doorWalk = _agentWalkCell(cell, false, function () {});
                        return doorWalk === 'issued' || doorWalk === 'deferred';
                    } catch (eDoorWalk) {
                        return false;
                    }
                };

                // Resolve an NPC to the cell it is standing on.
                if (wantCell == null && npcId) {
                    const found = _findNpcActor(npcId);
                    const actor = found && found.actor;
                    if (actor && actor.cell != null) {
                        wantCell = actor.cell;
                        stopAdjacent = true;
                    }
                    if (wantCell == null) {
                        return _agentResult(false, { npc_id: npcId, map_id: here,
                            npcs: details.npcs },
                            'npc ' + npcId + ' is not on map ' + here);
                    }
                }

                if (here == null || here === undefined) {
                    return _agentResult(false, { map_id: null },
                        'not in world yet: there is no current map');
                }

                // A cell id outside this map's grid must never reach the client's
                // pathfinder. Measured live: cell 99999 was accepted,
                // GameMapMovementRequestMessage went out for it, the handler
                // answered ok, and the session disconnected moments later. The
                // client's own cell count is the authority; terrain (one hex
                // digit per four cells) is the fallback when the renderer has
                // not published its map yet.
                if (wantCell != null) {
                    const mapCellsNow = (iso && iso.mapRenderer && iso.mapRenderer.map
                            && iso.mapRenderer.map.cells)
                        || (iso && iso.mapData && iso.mapData.cells) || null;
                    const cellCountNow = (mapCellsNow && mapCellsNow.length)
                        || (details.terrain ? details.terrain.length * 4 : 0);
                    if (wantCell < 0 || (cellCountNow > 0 && wantCell >= cellCountNow)) {
                        return _agentResult(false, { cell: wantCell, map_id: here,
                            cell_count: cellCountNow > 0 ? cellCountNow : null },
                            'cell ' + wantCell + ' is outside map ' + here + "'s grid"
                            + (cellCountNow > 0
                                ? ' (0..' + (cellCountNow - 1) + ')' : ''));
                    }
                }

                // The tutorial is the authority on what may happen next. Its gate is
                // checked here rather than left to the client because the client's
                // `gotoNeighbourMap` bypasses it: it walks to the border and sends a
                // transition the scenario then refuses, which looks like a stuck
                // character. Refusing up front names the restriction and hands the
                // caller the step it should follow instead.
                let tutorial = null;
                try { tutorial = _agentTutorial(); } catch (e) { tutorial = null; }
                const tutorialActive = !!(tutorial && tutorial.active);
                const allowedCells = tutorialActive ? tutorial.unblocked_cells : null;
                const tutorialHint = function () {
                    if (!tutorialActive) return '';
                    const parts = [];
                    if (tutorial.unblocked_npc_id != null) {
                        parts.push('tap NPC ' + tutorial.unblocked_npc_id);
                    }
                    if (allowedCells && allowedCells.length) {
                        parts.push('stand on cell ' + allowedCells.slice(0, 8).join('/'));
                    } else if (allowedCells) {
                        parts.push('stay where you are');
                    }
                    return parts.length ? ' Follow the tutorial step: '
                        + parts.join(', ') + '.' : '';
                };
                const refuseRestricted = function (stage, error, data) {
                    window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(), stage: stage,
                        from_map: data && data.map_id,
                        direction: data && data.direction,
                        to_map: data && data.target_map,
                        tutorial_step: tutorial.step_id,
                        can_change_map: tutorial.can_change_map,
                        unblocked_cells: allowedCells,
                        unblocked_npc_id: tutorial.unblocked_npc_id };
                    return _agentResult(false, data, error + tutorialHint());
                };

                if (tutorialActive && npcId
                        && tutorial.unblocked_npc_id != null
                        && Number(tutorial.unblocked_npc_id) !== Number(npcId)) {
                    return refuseRestricted('tutorial_blocked',
                        'the tutorial only allows NPC ' + tutorial.unblocked_npc_id
                        + ', not ' + npcId + '.',
                        { map_id: here, npc_id: npcId, target_map: null });
                }

                // A map id equal to the current map is not a transition. If a cell
                // came with it, fall through and walk there.
                if (wantMap && Number(wantMap) === Number(here)) {
                    if (wantCell == null && !dir) {
                        return _agentResult(true, { map_id: here, already_here: true });
                    }
                    wantMap = null;
                }

                // A direction alone names the exit: the destination is whatever the
                // client's map data says is on that edge.
                if (!wantMap && dir) {
                    const edge = exitFor(dir);
                    if (!edge && exits.length) {
                        // Other edges have real exits but this one does not: a
                        // neighbour id without a flagged cell is not an exit
                        // (measured: ChangeMapMessage to it is refused), and a
                        // door on this map leads somewhere else entirely. Refuse
                        // locally instead of sending a packet the server ignores.
                        return _agentResult(false, { map_id: here, direction: dir,
                            exits: exits, neighbours: details.neighbours,
                            doors: details.doors },
                            'no exit to the ' + dir + ' on map ' + here
                            + '; its exits are '
                            + exits.map(function (e) {
                                return e.direction + '->'
                                    + (e.map_id == null ? '?' : e.map_id);
                            }).join(', '));
                    }
                    if (!edge) {
                        // An interior map (an inn, a house, a solo area) has neighbours but
                        // no change-map cell: the way out is a door, and the client
                        // publishes nothing on the border to walk to. Asking the server
                        // for the transition from wherever the character stands does
                        // nothing -- measured live 2026-11-11 on map 146276352 (the
                        // Belladonna inn): `nav.goto {direction:left}` returned ok 280
                        // times in a row, the cell never changed, and the two doors that
                        // do lead out (cells 451 and 346, both -> 145490435) were never
                        // tried. So try the door first, and only ask the server directly
                        // when the map has no door at all.
                        const nearDir = details.neighbours && details.neighbours[dir];
                        let doorHere = nearDir != null
                            ? _agentDoorFor(here, Number(nearDir)) : null;
                        if (doorHere == null) {
                            // No door to that neighbour, but an interior with any door at
                            // all still has a way out; the planner re-plans from the map
                            // it lands on, which is how every human leaves a building.
                            // Prefer a door the character has *walked* onto over one it
                            // merely arrived on: an arrival cell is where a transition
                            // dropped the player, and measured live 2026-11-11 it can be
                            // unreachable from the rest of the room (map 146276352: the
                            // arrival door at 346 stopped the walk at cell 359, while the
                            // walked door at 451 is the one that leads out).
                            const allDoors = _agentDoorList(here);
                            let walkedDoor = null;
                            for (let dk = 0; dk < allDoors.length; dk++) {
                                if (allDoors[dk].via === 'walk') { walkedDoor = allDoors[dk]; break; }
                            }
                            doorHere = walkedDoor ? walkedDoor.cell
                                : (allDoors.length ? allDoors[0].cell : null);
                        }
                        // The door's own destination is what the walk reaches, which
                        // on an interior map is not the neighbour on the named edge:
                        // measured live, `direction: top` on the Belladonna inn
                        // walked door 451 and landed on 145490435 while the answer
                        // claimed to_map 146276609 (the top neighbour). Report the
                        // door's destination so the planner routes from where the
                        // character actually is.
                        let doorDest = nearDir != null ? Number(nearDir) : null;
                        if (doorHere != null) {
                            const doorListNow = _agentDoorList(here);
                            for (let dd2 = 0; dd2 < doorListNow.length; dd2++) {
                                if (Number(doorListNow[dd2].cell) === Number(doorHere)
                                        && doorListNow[dd2].to_map != null) {
                                    doorDest = Number(doorListNow[dd2].to_map);
                                    break;
                                }
                            }
                        }
                        if (doorHere != null && iso
                                && typeof iso._movePlayerOnMap === 'function') {
                            let walked = _agentWalkOntoDoor(doorHere, doorDest);
                            if (walked) {
                                window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(),
                                    stage: 'walk_to_door_by_direction', from_map: here,
                                    to_map: doorDest,
                                    direction: dir, cell: doorHere };
                                return _agentResult(true, { from_map: here,
                                    to_map: doorDest, door_to_map: doorDest,
                                    direction: dir, requested_direction: dir,
                                    cell: doorHere,
                                    via: 'isoEngine._movePlayerOnMap (door, no exit cell)'
                                        + (_agentDoorStepOff
                                            ? ' (door step off then on)' : ''),
                                    unverified: true });
                            }
                        }
                        if (nearDir != null && !(tutorialActive && tutorial.can_change_map
                                && tutorial.can_change_map[dir] === false)
                                && typeof iso._requestMapChange === 'function') {
                            window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(),
                                stage: 'change_requested_no_cell', from_map: here,
                                to_map: Number(nearDir), direction: dir };
                            iso._requestMapChange(Number(nearDir), dir);
                            return _agentResult(true, { from_map: here,
                                to_map: Number(nearDir), direction: dir,
                                via: 'isoEngine._requestMapChange (no exit cell published)',
                                unverified: true });
                        }
                        return _agentResult(false, { map_id: here, direction: dir,
                            exits: exits, neighbours: details.neighbours,
                            doors: details.doors },
                            'no exit to the ' + dir + ' on map ' + here
                            + (details.doors && details.doors.length
                                ? '; its doors are at cell '
                                  + details.doors.map(function (dd) {
                                      return dd.cell + '->' + dd.to_map;
                                  }).join(', ') : '; it publishes no door either'));
                    }
                    wantMap = edge.map_id != null ? Number(edge.map_id) : null;
                }

                // Cross to another map through the edge that leads there.
                // A fallback exit may carry no destination map id (flagged
                // cells, no live neighbour id): crossing by direction still
                // works because the client's own transition resolves the
                // neighbour itself, so `dir` alone enters here too.
                if ((wantMap || dir)
                        && (wantMap == null || Number(wantMap) !== Number(here))) {
                    const crossing = dir ? exitFor(dir) : exitTo(wantMap);
                    const crossingMap = (crossing && crossing.map_id != null)
                        ? Number(crossing.map_id) : null;
                    const requestCrossing = function () {
                        if (crossingMap != null) {
                            iso._requestMapChange(crossingMap, changeDir);
                        } else if (typeof iso.gotoNeighbourMap === 'function') {
                            iso.gotoNeighbourMap(changeDir, exitCell, 0, 0);
                        }
                    };
                    if (!crossing) {
                        // A remembered door on this map reaches the target directly.
                        // Stepping on the cell is the transition, so the walk *is* the
                        // whole request. Checked before the neighbour fallback because
                        // a door names a destination, not a map edge.
                        const doorCell = _agentDoorFor(here, wantMap);
                        if (doorCell != null && _agentWalkOntoDoor(doorCell, wantMap)) {
                            window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(),
                                stage: 'walk_to_door', from_map: here,
                                to_map: Number(wantMap), cell: doorCell };
                            return _agentResult(true, { from_map: here,
                                to_map: Number(wantMap), cell: doorCell,
                                via: 'isoEngine._movePlayerOnMap (remembered door cell)'
                                    + (_agentDoorStepOff
                                        ? ' (door step off then on)' : ''),
                                unverified: true });
                        }
                        // Same doorless-interior case, addressed by map id: the target
                        // is a known neighbour but the client published no cell for it.
                        let nearKey = null;
                        try {
                            for (const nk in (details.neighbours || {})) {
                                if (Number(details.neighbours[nk]) === Number(wantMap)) {
                                    nearKey = nk;
                                    break;
                                }
                            }
                        } catch (eNear) {}
                        if (nearKey && !exits.length && !(tutorialActive && tutorial.can_change_map
                                && tutorial.can_change_map[nearKey] === false)
                                && typeof iso._requestMapChange === 'function') {
                            window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(),
                                stage: 'change_requested_no_cell', from_map: here,
                                to_map: Number(wantMap), direction: nearKey };
                            iso._requestMapChange(Number(wantMap), nearKey);
                            return _agentResult(true, { from_map: here,
                                to_map: Number(wantMap), direction: nearKey,
                                via: 'isoEngine._requestMapChange (no exit cell published)' });
                        }
                        return _agentResult(false, { map_id: here, target_map: wantMap,
                            direction: dir, exits: exits, neighbours: details.neighbours },
                            'map ' + wantMap + ' is not adjacent to ' + here
                            + '; take one of the exits: '
                            + exits.map(function (e) {
                                return e.direction + '->'
                                    + (e.map_id == null ? '?' : e.map_id);
                            }).join(', '));
                    }
                    if (dir && wantMap != null && crossingMap == null) {
                        return _agentResult(false, { map_id: here, target_map: wantMap,
                            direction: dir, exits: exits },
                            'the ' + dir + ' exit on map ' + here + ' is flagged'
                            + ' but no live map object names its destination;'
                            + ' ask by direction alone, not by map id');
                    }
                    if (dir && wantMap != null && crossingMap != null
                            && crossingMap !== Number(wantMap)) {
                        return _agentResult(false, { map_id: here, target_map: wantMap,
                            direction: dir, exit_map: crossing.map_id, exits: exits },
                            'the ' + dir + ' exit leads to ' + crossing.map_id
                            + ', not ' + wantMap);
                    }
                    const changeDir = dir || crossing.direction;
                    if (tutorialActive && tutorial.can_change_map
                            && tutorial.can_change_map[changeDir] === false) {
                        return refuseRestricted('tutorial_blocked',
                            'the tutorial restricts map changes on the ' + changeDir
                            + ' edge, so the ' + changeDir + ' neighbour '
                            + crossing.map_id + ' cannot be reached yet.',
                            { map_id: here, target_map: crossingMap,
                              direction: changeDir });
                    }
                    let exitCell = wantCell;
                    const pool = (crossing.cells || []).slice();
                    if (exitCell == null || pool.indexOf(exitCell) < 0) {
                        // Advance past a border cell that did not cross: reached
                        // and still here (`change_requested_at_edge`,
                        // `walk_then_change` ended on it), refused
                        // (`walk_failed` noPath, `walk_stopped_short`), or a
                        // `walk_then_change` attempt older than 3 s with no map
                        // change (its walk stopped short somewhere en route —
                        // measured: cell 549 on 145752835 is unreachable from
                        // the north side, and rotation keyed only on arrival
                        // retried it forever). A walk still in flight is
                        // younger than that, so a caller polling faster than
                        // the walk cannot skip a good cell.
                        const edgeKey = here + ':' + changeDir;
                        const lastNav = window.__agentLastNav;
                        const navAgeMs = lastNav && lastNav.at != null
                            ? Date.now() - Number(lastNav.at) : 0;
                        const stalled = !!(lastNav && lastNav.from_map != null
                            && Number(lastNav.from_map) === Number(here)
                            && lastNav.direction === changeDir
                            && (lastNav.stage === 'change_requested_at_edge'
                                || lastNav.stage === 'walk_failed'
                                || lastNav.stage === 'walk_stopped_short'
                                || (lastNav.stage === 'walk_then_change'
                                    && lastNav.cell != null && details.cell != null
                                    && Number(lastNav.cell) === Number(details.cell))
                                || (lastNav.stage === 'walk_then_change' && navAgeMs > 3000)));
                        let idx = _agentEdgeTry[edgeKey] || 0;
                        if (stalled && pool.length > 1) {
                            idx = (idx + 1) % pool.length;
                            _agentEdgeTry[edgeKey] = idx;
                        }
                        exitCell = pool[idx] != null ? pool[idx] : pool[0];
                    } else {
                        _agentEdgeTry[here + ':' + changeDir] = Math.max(0,
                            pool.indexOf(exitCell));
                    }
                    if (exitCell == null) {
                        return _agentResult(false, { map_id: here, target_map: wantMap,
                            direction: changeDir, exits: exits },
                            'the client reports a ' + changeDir + ' neighbour but no '
                            + changeDir + ' border cell to walk to');
                    }
                    const outcome = { from_map: here, to_map: crossingMap,
                        requested_map: wantMap, direction: changeDir, cell: exitCell };
                    window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'walking_to_edge',
                        from_map: here, to_map: crossingMap,
                        direction: changeDir, cell: exitCell };
                    try {
                        // `gotoNeighbourMap` walks to the border and sends the change
                        // when the walk lands. A character already standing on a
                        // border cell has nothing to walk, so the transition is never
                        // sent: the call answers ok, the snapshot never changes, and
                        // the loop repeats the same crossing forever. Live tutorial:
                        // cell 322 was the left border cell and stage stayed
                        // `walk_then_change` across every attempt.
                        const currentCell = details.cell;
                        const atEdge = currentCell != null && (crossing.cells || [])
                            .some(function (c) { return Number(c) === Number(currentCell); });
                        if (atEdge) {
                            // A change asked for while the character already stands on
                            // the border cell is answered by the page and ignored by the
                            // client: the transition fires on the movement that ends on
                            // the cell. Live 2026-10-29 (build 2026-10-29bf), map
                            // 145490434 cells 535 and 21: twelve direct requests, zero
                            // map changes, three at each cell. Step off first and let the
                            // client's own walk back trigger the crossing. A tutorial
                            // with a cell gate is left exactly as it was -- stepping off
                            // would leave the cells the step allows.
                            const edgeAvoid = [];
                            for (let ea = 0; ea < exits.length; ea++) {
                                const eaCells = exits[ea].cells || [];
                                for (let eac = 0; eac < eaCells.length; eac++) {
                                    edgeAvoid.push(Number(eaCells[eac]));
                                }
                            }
                            const pin = tutorialActive && allowedCells;
                            const offEdge = pin ? null : _agentStepOffCell(currentCell, edgeAvoid);
                            if (offEdge != null && typeof iso._movePlayerOnMap === 'function'
                                    && typeof iso._requestMapChange === 'function') {
                                window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(),
                                    stage: 'edge_step_off', from_map: here,
                                    to_map: crossingMap,
                                    direction: changeDir, cell: exitCell, off: offEdge };
                                // Walk back with the client's own two steps by hand
                                // (walk, arrived on the cell, request the change)
                                // instead of gotoNeighbourMap: measured live, that
                                // call cancels the actor movement to retry itself,
                                // which drops the step-off callback it was chained
                                // from, and the crossing never fired. Chaining the
                                // walks through _agentWalkCell keeps one movement
                                // outstanding at a time, as the client requires.
                                _agentWalkCell(offEdge, false, function () {
                                    _agentWalkCell(exitCell, false, function (errBack, reachedBack) {
                                        if (errBack || reachedBack == null
                                                || Number(reachedBack) !== Number(exitCell)) {
                                            window.__agentLastNav = { action_id: args && args.__action_id || null,
                                                at: Date.now(), stage: 'walk_stopped_short',
                                                from_map: here,
                                                to_map: crossingMap,
                                                direction: changeDir, cell: exitCell,
                                                off: offEdge,
                                                reached: reachedBack == null ? null : Number(reachedBack),
                                                via: 'step off, walk back short' };
                                            return;
                                        }
                                        window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(),
                                            stage: 'change_requested', from_map: here,
                                            to_map: crossingMap,
                                            direction: changeDir, cell: exitCell,
                                            off: offEdge,
                                            via: '_movePlayerOnMap back onto the border cell, then _requestMapChange' };
                                        requestCrossing();
                                    });
                                });
                                // Fallback: a movement STARTING on an exit cell
                                // may never be confirmed (measured live on
                                // 145752835 cell 554: the step-off walk went
                                // unanswered, the callback never fired, and the
                                // crossing hung forever at edge_step_off). If
                                // 4 s later the character still stands on the
                                // exit cell of the same map, ask directly.
                                setTimeout(function () {
                                    try {
                                        const uaNow = window.isoEngine
                                            && window.isoEngine.actorManager
                                            && window.isoEngine.actorManager.userActor;
                                        const mrNow = window.isoEngine
                                            && window.isoEngine.mapRenderer;
                                        const stillHere = mrNow && mrNow.map
                                            && Number(mrNow.map.id) === Number(here);
                                        if (stillHere && uaNow && uaNow.cellId != null
                                                && Number(uaNow.cellId) === Number(exitCell)
                                                && typeof iso._requestMapChange === 'function') {
                                            window.__agentLastNav = { action_id: args && args.__action_id || null,
                                                at: Date.now(), stage: 'change_requested_at_edge',
                                                from_map: here,
                                                to_map: crossingMap,
                                                direction: changeDir, cell: exitCell,
                                                via: '_requestMapChange (step-off walk unconfirmed)' };
                                            requestCrossing();
                                        }
                                    } catch (eFb) {}
                                }, 4000);
                                outcome.via = 'isoEngine._movePlayerOnMap (step off the '
                                    + 'border cell, then walk back on)';
                                return _agentResult(true, outcome);
                            }
                            if (typeof iso._requestMapChange === 'function') {
                                requestCrossing();
                                outcome.via = 'isoEngine._requestMapChange';
                                window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(),
                                    stage: 'change_requested_at_edge', from_map: here,
                                    to_map: crossingMap,
                                    direction: changeDir, cell: currentCell };
                                return _agentResult(true, outcome);
                            }
                        }
                        if (typeof iso.gotoNeighbourMap === 'function') {
                            // The x/y arguments only position the border arrow. The
                            // transition itself uses the direction and the cell.
                            iso.gotoNeighbourMap(changeDir, exitCell, 0, 0);
                            outcome.via = 'isoEngine.gotoNeighbourMap';
                            window.__agentLastNav = Object.assign({}, window.__agentLastNav,
                                { stage: 'walk_then_change', via: outcome.via });
                            return _agentResult(true, outcome);
                        }
                        if (typeof iso._movePlayerOnMap !== 'function'
                                || typeof iso._requestMapChange !== 'function') {
                            return _agentResult(false, outcome,
                                'the client has no map transition method');
                        }
                        const moved = _agentWalkCell(exitCell, false,
                            function (err, reached) {
                                if (err) {
                                    window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(),
                                        stage: 'walk_failed', from_map: here,
                                        to_map: crossingMap,
                                        direction: changeDir, cell: exitCell,
                                        error: String(err) };
                                    return;
                                }
                                if (reached != null && Number(reached) !== Number(exitCell)) {
                                    window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(),
                                        stage: 'walk_stopped_short', from_map: here,
                                        to_map: crossingMap,
                                        direction: changeDir, cell: exitCell,
                                        reached: reached };
                                    return;
                                }
                                requestCrossing();
                                window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(),
                                    stage: 'change_requested', from_map: here,
                                    to_map: crossingMap,
                                    direction: changeDir, cell: exitCell };
                            });
                        if (moved === 'no_path' || moved === 'unavailable') {
                            return _agentResult(false, outcome,
                                'no path to the ' + changeDir + ' border cell ' + exitCell);
                        }
                        outcome.via = 'isoEngine._movePlayerOnMap';
                        return _agentResult(true, outcome);
                    } catch (e) {
                        window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'map_change_failed',
                            from_map: here, to_map: crossingMap,
                            direction: changeDir, cell: exitCell, error: String(e) };
                        return _agentResult(false, outcome, 'map change failed: ' + e);
                    }
                }

                // Same map: walk to the cell.
                if (wantCell == null) {
                    return _agentResult(false, { map_id: here, exits: exits },
                        'nav.goto needs one of: cell, npc_id, direction, or a map_id '
                        + 'different from ' + here);
                }
                if (tutorialActive && allowedCells && !stopAdjacent && details.cell != null
                        && Number(wantCell) !== Number(details.cell)
                        && allowedCells.indexOf(Number(wantCell)) < 0) {
                    return refuseRestricted('tutorial_blocked',
                        'the tutorial only lets the character stand on '
                        + (allowedCells.length ? allowedCells.slice(0, 10).join('/')
                            : 'no cell') + ', not cell ' + wantCell + '.',
                        { map_id: here, target_map: null });
                }
                if (!iso || typeof iso._movePlayerOnMap !== 'function') {
                    return _agentResult(false, null, 'isoEngine._movePlayerOnMap unavailable');
                }
                const walkOutcome = { cell: wantCell, map_id: here,
                    via: 'isoEngine._movePlayerOnMap' };
                window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'walking',
                    from_map: here, cell: wantCell };
                // If this walk ends in a map change, this cell is the door. The
                // interval reads the closure binding, so both are kept in step.
                window.__agentDoorHint = { at: Date.now(), map: here, cell: wantCell };
                try { _agentDoorHint = window.__agentDoorHint; } catch (eHint) {}
                try {
                    // The callback fires after the server confirms; the request itself
                    // goes out synchronously inside the call, so ok here means "asked",
                    // and the next state.snapshot says whether the character moved.
                    const walkedState = _agentWalkCell(wantCell, stopAdjacent, function (err, reached) {
                        if (err) {
                            walkOutcome.error = String(err);
                            window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(),
                                stage: 'walk_failed', from_map: here, cell: wantCell,
                                error: String(err) };
                        } else {
                            window.__agentLastNav = {
                                action_id: args && args.__action_id || null,
                                at: Date.now(), stage: !stopAdjacent && reached != null
                                    && Number(reached) !== Number(wantCell)
                                    ? 'walk_stopped_short' : 'walk_confirmed', from_map: here,
                                cell: reached == null ? null : Number(reached),
                                requested_cell: wantCell
                            };
                        }
                    });
                    if (walkedState === 'no_path' || walkedState === 'unavailable') {
                        // The client's adjacency form is the one that fails live:
                        // `noPath:242:269` while cells 243/241/258/289 beside the same
                        // target all take a walk. Fall back to walking onto a free
                        // neighbour ourselves, nearest first, and say which cell it was.
                        if (stopAdjacent) {
                            const besideNav = _agentWalkBeside(wantCell, function (reached) {
                                window.__agentLastNav = {
                                    action_id: args && args.__action_id || null,
                                    at: Date.now(), stage: 'walk_confirmed', from_map: here,
                                    cell: reached, requested_cell: wantCell
                                };
                            });
                            if (besideNav != null) {
                                walkOutcome.cell = besideNav;
                                walkOutcome.adjacent_to = wantCell;
                                walkOutcome.via = 'walk beside (neighbour of the target)';
                                window.__agentLastNav = { action_id: args && args.__action_id || null, at: Date.now(),
                                    stage: 'walking_beside', from_map: here,
                                    cell: besideNav, adjacent_to: wantCell };
                                window.__agentDoorHint = { at: Date.now(),
                                    map: here, cell: besideNav };
                                try { _agentDoorHint = window.__agentDoorHint; }
                                catch (eHint2) {}
                                return _agentResult(true, walkOutcome);
                            }
                            const navReport = window.__agentWalkBeside || {};
                            return _agentResult(false, walkOutcome,
                                'no path to cell ' + wantCell + ' on map ' + here
                                + '; free cells beside it: '
                                + ((navReport.candidates || []).join('/') || 'none')
                                + (navReport.tried && navReport.tried.length
                                    ? ' (refused: ' + navReport.tried.join('/') + ')'
                                    : ''));
                        }
                        return _agentResult(false, walkOutcome,
                            'no path to cell ' + wantCell + ' on map ' + here);
                    }
                } catch (e) {
                    return _agentResult(false, walkOutcome, 'movement failed: ' + e);
                }
                return _agentResult(true, walkOutcome);
            },
            // Diagnostic: report the shape of the client's own objects.
            //
            // The snapshot reader assumes window.gui.playerData.character holds id,
            // name, level, position and hp. On a live client standing on 4,-21 it
            // returned null for every one of them, which made the agent believe there
            // was no character and nothing to act on. Guessing a second set of field
            // names would repeat the mistake, so this asks the client what it has.
            // Re-inject the agent script without restarting the app.
            //
            // mobile-disguise.js is registered with AddScriptToExecuteOnDocumentCreated,
            // so it runs again on any page load. Reloading the page therefore picks up
            // whatever is on disk right now. Without this, every client-side fix needed
            // a full app restart, and with no auto-launch that meant losing the session.
            // What the client knows about the current map, so cross-map routing can be
            // built on its data instead of a guess. `getChangeMapFlags(cell)` tells us
            // which border cell leads off this map; the *destination* ids come from the
            // server's map information, and this reports wherever they landed.
            'debug.scenario': function() {
                const out = {};
                const sm = window.gui && window.gui.scenarioManager;
                const pd = window.gui && window.gui.playerData;
                const wc = window.gui && window.gui.windowsContainer;
                let mgr = wc && wc.windowManager;
                if (!mgr && wc) {
                    const kids = wc._childrenList || [];
                    for (let i = 0; i < kids.length && !mgr; i++) {
                        if (kids[i] && kids[i].windowManager) mgr = kids[i].windowManager;
                    }
                }
                const val = function (fn) {
                    try { let v = fn(); return v === undefined ? '__undefined' : v; }
                    catch (e) { return 'ERR:' + e; }
                };
                out.scenario_keys = val(function () { return sm ? Object.keys(sm).slice(0, 60) : null; });
                out.current_step = val(function () { return sm && sm.currentStep; });
                out.current_tutorial = val(function () {
                    return sm && (sm.currentTutorial || sm.scenarioId || sm.tutorialId);
                });
                out.step_3841 = val(function () {
                    return sm && typeof sm._getCurrentStepFromTutorial === 'function'
                        ? sm._getCurrentStepFromTutorial(3841) : null;
                });
                out.player_objective = val(function () { return pd && pd.shieldTutorialQuestObjective; });
                out.in_dialog = val(function () { return pd && pd.isInDialog; });
                out.equipment_open = val(function () {
                    return mgr && typeof mgr.getWindow === 'function'
                        ? !!(mgr.getWindow('equipment') || {}).openState : null;
                });
                out.open_windows = val(function () {
                    return mgr && typeof mgr.getOpenWindows === 'function'
                        ? mgr.getOpenWindows() : null;
                });
                out.menu_bar_keys = val(function () {
                    return window.gui && window.gui.menuBar
                        ? Object.keys(window.gui.menuBar).slice(0, 40) : null;
                });
                return _agentResult(true, out);
            },
            'debug.ui': function(args) {
                // Test-only UI driver: opens one of the game's own windows through its
                // window container. The tutorial's "open inventory" step waits on the
                // equipment window's open event, and no agent tool owns a menu tap.
                args = args || {};
                const wc = window.gui && window.gui.windowsContainer;
                if (!wc) return _agentResult(false, null, 'window container is not exposed');
                const name = String(args.window || args.name || '');
                // windowsContainer is a UI element; the manager is attached to the
                // window objects registered with it (`windowManager`).
                let mgr = wc.windowManager || null;
                if (!mgr) {
                    const kids = wc._childrenList || [];
                    for (let i = 0; i < kids.length && !mgr; i++) {
                        if (kids[i] && kids[i].windowManager) mgr = kids[i].windowManager;
                    }
                }
                if (!mgr) return _agentResult(false, null, 'window manager is not reachable');
                let w = null;
                try { w = typeof mgr.getWindow === 'function' ? mgr.getWindow(name) : null; }
                catch (e4) {}
                if (!name) {
                    const methods = [];
                    try {
                        for (const k in mgr) {
                            if (typeof mgr[k] === 'function') methods.push(k);
                        }
                    } catch (e5) {}
                    return _agentResult(true, { methods: methods.slice(0, 40),
                                                has_getWindow: typeof mgr.getWindow === 'function' });
                }
                const result = { window: name, opened: !!(w && w.openState) };
                if (args.close) {
                    try {
                        if (typeof mgr.close === 'function') { mgr.close(name); result.via = 'manager.close'; }
                        else return _agentResult(false, result, 'window manager has no close');
                    } catch (e7) { return _agentResult(false, result, 'close failed: ' + e7); }
                    result.opened = !!(w && w.openState);
                    return _agentResult(true, result);
                }
                const params = args.params && typeof args.params === 'object'
                    ? args.params : undefined;
                try {
                    if (typeof mgr.open === 'function') {
                        mgr.open(name, params); result.via = 'manager.open';
                    } else if (typeof mgr['switch'] === 'function') {
                        mgr['switch'](name, params); result.via = 'manager.switch';
                    } else {
                        return _agentResult(false, result, 'window manager has no open/switch');
                    }
                } catch (e6) { return _agentResult(false, result, 'open failed: ' + e6); }
                result.opened = !!(w && w.openState);
                return _agentResult(true, result);
            },
            'debug.stat_upgrade': function(args) {
                // Test-only: the tutorial's statistics step waits for statsPoints<=0
                // and no agent tool owns the characteristics "+" tap. The packet is
                // the one the characUpdate window's confirm button sends.
                args = args || {};
                const ids = { vitality: 11, wisdom: 12, strength: 10,
                            intelligence: 15, chance: 13, agility: 14 };
                let statId = _agentNum(args.stat_id);
                if (statId == null && typeof args.stat === 'string') {
                    statId = ids[args.stat.toLowerCase()] || null;
                }
                if (statId == null) statId = ids.strength;
                const pd = window.gui && window.gui.playerData;
                const main = pd && pd.characters && pd.characters.mainCharacter;
                const charac = main && main.characteristics;
                const remaining = charac && charac.statsPoints != null
                    ? Number(charac.statsPoints) : null;
                let points = _agentNum(args.points);
                if (remaining != null && (points == null || points > remaining)) points = remaining;
                if (points == null || !(points > 0)) {
                    return _agentResult(false, { stats_points: remaining },
                        'no unspent stat points');
                }
                // Measured: this client accepted StatsUpgradeRequestMessage (strength
                // 0->10); the Hero* variant was ignored. `hero:true` opts into it.
                const msg = args.hero ? 'HeroStatsUpgradeRequestMessage'
                    : 'StatsUpgradeRequestMessage';
                window.dofus.sendMessage(msg, { statId: statId,
                    pointsUsed: Math.floor(points), useAdditional: false });
                return _agentResult(true, { message: msg, stat_id: statId,
                    points_used: Math.floor(points), stats_points_before: remaining });
            },
            'char.build': function(args) {
                // Level-up housekeeping as a build decision: unspent stat points go
                // into the element of the character's best damage spell, and unspent
                // spell points raise that same spell. Nothing here is per-class; the
                // element comes from the live damage effect (client action table
                // 96 water, 97 earth, 98 air, 99 fire, 100 neutral) and the stat id
                // is the one the characteristics window's "+" sends.
                args = args || {};
                const pd = window.gui && window.gui.playerData;
                const main = pd && pd.characters && pd.characters.mainCharacter;
                const chc = main && main.characteristics;
                const sd = main && main.spellData;
                const fm = window.gui && window.gui.fightManager;
                let myId = null;
                try {
                    myId = (pd.characters && pd.characters.controlledCharacterId != null)
                        ? Number(pd.characters.controlledCharacterId) : null;
                } catch (e) {}
                if (myId == null && pd.characterBaseInformations) {
                    myId = Number(pd.characterBaseInformations.id);
                }
                if (!chc || !sd) return _agentResult(false, null, 'characteristics unavailable');
                const elementOf = {91: 'water', 92: 'earth', 93: 'air', 94: 'fire',
                                 95: 'neutral', 96: 'water', 97: 'earth',
                                 98: 'air', 99: 'fire', 100: 'neutral'};
                const statOf = {water: 13, earth: 10, air: 14, fire: 15, neutral: 10};
                const statName = {water: 'chance', earth: 'strength', air: 'agility',
                                fire: 'intelligence', neutral: 'strength'};
                let spells = {};
                try { spells = sd.getSpellListDependingOnGameMode() || {}; } catch (e) {}
                let best = null;
                for (const k in spells) {
                    if (!Object.prototype.hasOwnProperty.call(spells, k)) continue;
                    const sp = spells[k];
                    if (!sp || !sp.spellLevel) continue;
                    const lvl = sp.spellLevel;
                    const fx = lvl.effects || [];
                    let dmg = null;
                    for (let i = 0; i < fx.length; i++) {
                        const e = fx[i] || {};
                        const el = elementOf[Number(e.effectId)];
                        if (!el) continue;
                        const mid = ((Number(e.diceNum) || 0) + (Number(e.diceSide) || 0)) / 2;
                        if (mid > 0) { dmg = { mid: mid, element: el }; break; }
                    }
                    if (!dmg) continue;
                    const ap = Number(lvl.apCost) || 1;
                    let score = dmg.mid / Math.max(1, ap);
                    let status = null;
                    try { status = sd.getSpellStatus(Number(k)); } catch (e2) {}
                    // Prefer a spell the client will actually let us cast; a
                    // state-gated one still counts, because the page casts its
                    // enabler before it (G37).
                    let castable = false;
                    try {
                        castable = fm && myId != null
                            ? !!fm.canCastThisSpell(myId, Number(k)) : false;
                    } catch (e3) {}
                    const bias = castable ? 1.15 : (Number(status) === 2 ? 1.0 : 0.6);
                    score *= bias;
                    if (!best || score > best.score) {
                        best = { id: Number(k), score: score, element: dmg.element,
                                 ap: ap, level: Number(sp.level) || 1,
                                 castable: castable };
                    }
                }
                const statsLeft = _agentNum(chc.statsPoints);
                const spellsLeft = _agentNum(chc.spellsPoints);
                const out = { stats_points: statsLeft, spells_points: spellsLeft,
                            spell: best ? best.id : null,
                            element: best ? best.element : null };
                if (!best) {
                    return _agentResult(false, out,
                        'no damage spell to build around');
                }
                if (args.dry_run) return _agentResult(true, out);
                let spent = 0;
                if (statsLeft != null && statsLeft > 0
                        && !(args.stats === false)) {
                    const statId = best.element ? statOf[best.element] : 10;
                    window.dofus.sendMessage('StatsUpgradeRequestMessage', {
                        statId: statId, pointsUsed: Math.floor(statsLeft),
                        useAdditional: false });
                    spent = Math.floor(statsLeft);
                    out.stat = statName[best.element] || 'strength';
                    out.stat_id = statId;
                    out.stats_spent = spent;
                }
                let upgradedTo = null;
                if (spellsLeft != null && spellsLeft > 0 && !(args.spells === false)) {
                    const next = best.level + 1;
                    _cmSend('SpellChangeRequestMessage',
                        { spells: [{ spellId: best.id, spellLevel: next }] });
                    upgradedTo = next;
                    out.spell_rank_requested = next;
                    out.spell_rank_before = best.level;
                }
                out.note = 'stat points are spent in one message; a spell rank '
                    + 'change is only confirmed by the server on the next read';
                return _agentResult(spent > 0 || upgradedTo != null, out,
                    spent > 0 || upgradedTo != null ? null
                        : 'no unspent points to spend');
            },
            'debug.npc_menu': function(args) {
                // Test-only: open the client's own NPC contextual menu path. Unlike
                // the raw NpcGenericActionRequestMessage, this fires the scenario's
                // NPC_INTERACTION condition first (the tutorial's claim) and only then
                // decides between highlight and action, exactly like a player's tap.
                args = args || {};
                let npc = _agentNum(args.npc_id != null ? args.npc_id : args.id);
                if (npc == null) return _agentResult(false, null, 'npc_menu needs npc_id');
                const found = _findNpcActor(npc);
                const actor = found && found.actor;
                if (!actor) {
                    let here = [];
                    try { here = _listNpcActors(); } catch (e) {}
                    return _agentResult(false, { npc_id: npc, npcs_here: here },
                        'npc ' + npc + ' is not on this map');
                }
                const cid = actor.contextualId != null ? Number(actor.contextualId) : null;
                const am = window.actorManager
                    || (window.isoEngine && window.isoEngine.actorManager) || null;
                let live = null;
                try { live = (am && cid != null && typeof am.getActor === 'function') ? am.getActor(cid) : null; }
                catch (e3) { live = null; }
                if (!live && typeof am.getActorFromNpcId === 'function') {
                    try { live = am.getActorFromNpcId(npc); } catch (e4) { live = null; }
                }
                if (!live || typeof live.openNpcContextualMenu !== 'function') {
                    return _agentResult(false, { npc_id: npc, contextual_id: cid },
                        'the live actor has no openNpcContextualMenu');
                }
                let res = null;
                try { res = live.openNpcContextualMenu(); } catch (e2) {
                    return _agentResult(false, { npc_id: npc }, 'openNpcContextualMenu threw: ' + e2);
                }
                return _agentResult(true, { npc_id: npc, cell: actor.cell != null ? actor.cell : null,
                    via: 'actor.openNpcContextualMenu', returned: res == null ? null : String(res).slice(0, 60) });
            },
            'debug.scenario_condition': function(args) {
                // Test-only: fire one of the client's own scenario condition types.
                // Every tutorial step that waits on a UI event (window opened,
                // placement tap, spell upgrade confirmed, ...) is advanced by
                // `scenarioManager.checkCondition(type)`, which is what the UI calls;
                // the step's own endingCondition then claims its objective.
                args = args || {};
                const sm = window.gui && window.gui.scenarioManager;
                if (!sm || typeof sm.checkCondition !== 'function') {
                    return _agentResult(false, null, 'scenarioManager.checkCondition unavailable');
                }
                const enumObj = sm.conditionTypeEnum || {};
                let type = _agentNum(args.type != null ? args.type : args.condition);
                if (type == null && typeof args.name === 'string') {
                    type = enumObj[String(args.name).toUpperCase()];
                }
                if (type == null) {
                    return _agentResult(false, { types: enumObj },
                        'scenario_condition needs type (number) or name');
                }
                sm.checkCondition(type, args.data && typeof args.data === 'object'
                    ? args.data : undefined);
                return _agentResult(true, { condition: type });
            },
            'debug.spell_upgrade': function(args) {
                // Test-only: the tutorial's spells step wants one usable spell at
                // level > 1 and no agent tool owns the grimoire's upgrade button.
                // This sends the same request the button does: {spellId} only.
                args = args || {};
                const pd = window.gui && window.gui.playerData;
                const main = pd && pd.characters && pd.characters.mainCharacter;
                const sd = main && main.spellData;
                const charac = main && main.characteristics;
                const pts = charac && charac.spellsPoints != null
                    ? Number(charac.spellsPoints) : null;
                if (!sd) return _agentResult(false, { spells_points: pts },
                    'spell data unavailable');
                const want = _agentNum(args.spell_id != null ? args.spell_id : args.id);
                let chosen = want;
                if (chosen == null) {
                    try {
                        const statuses = sd._spellsStatus || {};
                        for (const k in statuses) {
                            if (!Object.prototype.hasOwnProperty.call(statuses, k)) continue;
                            if (Number(statuses[k]) !== 2) continue;
                            const sp = sd.spells && sd.spells[k];
                            if (!sp || Number(sp.level) !== 1) continue;
                            chosen = Number(k);
                            break;
                        }
                    } catch (e) {}
                }
                if (chosen == null) {
                    return _agentResult(false, { spells_points: pts },
                        'no level-1 usable spell to upgrade');
                }
                if (pts != null && pts <= 0) {
                    return _agentResult(false, { spell_id: chosen, spells_points: pts },
                        'no unspent spell points');
                }
                let lvl = _agentNum(args.level);
                if (lvl == null) lvl = 2;
                // The grimoire's own path (bundle): SpellChangeRequestMessage with a
                // list of {spellId, spellLevel}, then checkCondition(CONFIRM_UPGRADE_SPELL)
                // so the tutorial scenario sees the confirmation. SpellUpgradeRequestMessage
                // was acked and ignored by this server.
                const r = _cmSend('SpellChangeRequestMessage',
                    { spells: [{ spellId: chosen, spellLevel: lvl }] });
                let confirmed = null;
                try {
                    const sm = window.gui && window.gui.scenarioManager;
                    if (sm && typeof sm.checkCondition === 'function'
                            && sm.conditionTypeEnum
                            && sm.conditionTypeEnum.CONFIRM_UPGRADE_SPELL != null) {
                        sm.checkCondition(sm.conditionTypeEnum.CONFIRM_UPGRADE_SPELL);
                        confirmed = sm.conditionTypeEnum.CONFIRM_UPGRADE_SPELL;
                    }
                } catch (e) {}
                return _agentResult(r.ok, { spell_id: chosen, spell_level: lvl,
                    spells_points_before: pts, condition: confirmed },
                    r.ok ? null : r.error);
            },
            'debug.spell_probe': function(args) {
                // Test-only: why does the client refuse a class spell in combat?
                // `canCastThisSpell` is one boolean built from ~8 gates, so a live
                // fight that only offers the weapon says nothing about which gate
                // closed. This replays each gate per spell and reports the first
                // one that fails, which is what a planner needs to know.
                args = args || {};
                const pd = window.gui && window.gui.playerData;
                const main = pd && pd.characters && pd.characters.mainCharacter;
                const sd = main && main.spellData;
                const fm = window.gui && window.gui.fightManager;
                const charac = main && main.characteristics;
                let myId = null;
                try {
                    myId = (pd.characters && pd.characters.controlledCharacterId != null)
                        ? Number(pd.characters.controlledCharacterId) : null;
                } catch (e) {}
                if (myId == null && pd.characterBaseInformations) {
                    myId = Number(pd.characterBaseInformations.id);
                }
                if (!sd) return _agentResult(false, null, 'spell data unavailable');
                const apNow = charac && charac.actionPointsCurrent != null
                    ? Number(charac.actionPointsCurrent) : null;
                let list = {};
                try { list = sd.getSpellListDependingOnGameMode() || {}; } catch (e) {}
                let fighter = null, states = [];
                try {
                    fighter = fm && fm.getFighter ? fm.getFighter(myId) : null;
                    states = (fighter && fighter.states) || [];
                } catch (e) {}
                const only = args.ids ? String(args.ids).split(',') : null;
                const rows = [];
                for (const k in (sd.spells || {})) {
                    if (!Object.prototype.hasOwnProperty.call(sd.spells, k)) continue;
                    if (only && only.indexOf(String(k)) < 0) continue;
                    const sp = sd.spells[k];
                    if (!sp) continue;
                    const row = { id: Number(k), level: sp.level != null ? Number(sp.level) : null };
                    try { row.status = sd.getSpellStatus(Number(k)); } catch (e) { row.status = null; }
                    let listed = null;
                    try { listed = list[k] || list[Number(k)] || null; } catch (e) {}
                    row.listed = !!listed;
                    row.is_loaded = listed ? !!listed.isLoaded : null;
                    row.is_weapon = !!(listed && listed.isWeapon && listed.isWeapon());
                    try {
                        row.ap_cost = listed && listed.getProperty
                            ? Number(listed.getProperty('apCost')) : null;
                    } catch (e) { row.ap_cost = null; }
                    row.ap_current = apNow;
                    if (listed && listed.getProperty) {
                        try {
                            const forb = listed.getProperty('statesForbidden');
                            if (forb && forb.length) row.states_forbidden = forb;
                        } catch (e) {}
                        try {
                            const req = listed.getProperty('statesRequired');
                            if (req && req.length) row.states_required = req;
                        } catch (e) {}
                    }
                    let gate = null;
                    try {
                        if (fm && typeof fm.canControlCharacterId === 'function'
                                && !fm.canControlCharacterId(myId)) gate = 'cannot_control';
                    } catch (e) {}
                    if (!gate && row.status == null) gate = 'status_unknown';
                    if (!gate && Number(row.status) !== 2) gate = 'status_' + row.status;
                    if (!gate && !row.listed) gate = 'not_listed';
                    if (!gate && row.is_loaded === false) gate = 'not_loaded';
                    if (!gate && row.ap_cost != null && apNow != null
                            && row.ap_cost > apNow) gate = 'ap_' + row.ap_cost + '>' + apNow;
                    if (!gate && row.states_forbidden && states.length) {
                        for (let sf = 0; sf < row.states_forbidden.length; sf++) {
                            if (states.indexOf(row.states_forbidden[sf]) >= 0) {
                                gate = 'forbidden_state_' + row.states_forbidden[sf];
                                break;
                            }
                        }
                    }
                    if (!gate && row.states_required) {
                        for (let sr = 0; sr < row.states_required.length; sr++) {
                            if (states.indexOf(row.states_required[sr]) < 0) {
                                gate = 'missing_state_' + row.states_required[sr];
                                break;
                            }
                        }
                    }
                    let fs = null;
                    try {
                        fs = fighter && fighter.spells ? fighter.spells[k] : null;
                        if (fs) {
                            row.cooldown = Number(fs.getCooldown ? fs.getCooldown() : 0);
                            row.cast_this_turn = fs.castingData
                                ? Number(fs.castingData.castThisTurn) : null;
                        }
                    } catch (e) {}
                    if (!gate && row.cooldown > 0) gate = 'cooldown_' + row.cooldown;
                    row.gate = gate;
                    let castable = null;
                    try {
                        castable = fm && myId != null
                            ? !!fm.canCastThisSpell(myId, Number(k)) : null;
                    } catch (e) { castable = 'threw:' + String(e).slice(0, 60); }
                    row.can_cast = castable;
                    rows.push(row);
                }
                rows.sort(function (x, y) { return x.id - y.id; });
                return _agentResult(true, { my_id: myId, ap_current: apNow,
                    fighter_present: !!fighter, states: states,
                    count: rows.length, spells: rows });
            },
            'auth.guest': function(args) {
                try {
                    if (typeof window.__dfRegisterGuest !== 'function') {
                        return { ok: false, data: null, error: '__dfRegisterGuest not available' };
                    }
                    const res = window.__dfRegisterGuest();
                    return { ok: !!(res && res.ok), data: res, error: (res && !res.ok) ? res.why : null };
                } catch (e) {
                    return { ok: false, data: null, error: String(e) };
                }
            },

            'debug.ui_click': function(args) {
                // Test-only: tap the first visible element matching a CSS selector.
                // The menu icons carry stable classes (`menuIconMap`,
                // `menuIconBook`, `shopBtn`, ...), so a selector beats guessing
                // screen coordinates from a screenshot. Fires the same synthetic
                // event sequence debug.tap_text uses.
                args = args || {};
                const sel = String(args.selector || '').trim();
                if (!sel) return _agentResult(false, null, 'ui_click needs selector');
                let nodes = null;
                try { nodes = document.querySelectorAll(sel); } catch (e) {
                    return _agentResult(false, { selector: sel }, 'bad selector: ' + e);
                }
                let found = 0;
                for (let i = 0; i < nodes.length; i++) {
                    const el = nodes[i];
                    const r = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
                    if (!r || !r.width || !r.height) continue;
                    found += 1;
                    if (found < (Number(args.index) || 0) + 1) continue;
                    const o = { clientX: Math.round(r.left + r.width / 2),
                              clientY: Math.round(r.top + r.height / 2),
                              bubbles: true, cancelable: true, view: window };
                    try {
                        el.dispatchEvent(new PointerEvent('pointerdown', o));
                        el.dispatchEvent(new PointerEvent('pointerup', o));
                        el.dispatchEvent(new MouseEvent('mousedown', o));
                        el.dispatchEvent(new MouseEvent('mouseup', o));
                        el.dispatchEvent(new MouseEvent('click', o));
                        if (typeof el.click === 'function') el.click();
                    } catch (e3) {
                        return _agentResult(false, { selector: sel }, 'click threw: ' + e3);
                    }
                    return _agentResult(true, { selector: sel, matches: nodes.length,
                        class: String(el.className || '').slice(0, 80) });
                }
                return _agentResult(false, { selector: sel, nodes: nodes.length },
                    'no visible element matches "' + sel + '"');
            },
            'debug.dom': function(args) {
                // Test-only: describe the DOM instead of the object graph.
                //
                // `debug.inspect` walks dotted paths from `window`, so it can say what a manager
                // holds but never what a *window* contains -- which is the question a stuck UI
                // step actually asks ("the bag is open, what inside it can be pressed?").
                // Two modes, both bounded: a flat scan filtered by `match` (substring on class/id/
                // text, the fast way to find a window's rows), and a recursive dump of one subtree.
                args = args || {};
                const sel = String(args.selector || '*').trim() || '*';
                let limit = _agentNum(args.limit);
                if (limit == null || limit <= 0) limit = 40;
                if (limit > 200) limit = 200;
                let nodes;
                try { nodes = document.querySelectorAll(sel); } catch (e) {
                    return _agentResult(false, { selector: sel }, 'bad selector: ' + e);
                }

                const describe = function (el) {
                    const r = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
                    let cls = '';
                    try { cls = String(el.className || ''); } catch (e) { cls = ''; }
                    let txt = '';
                    try {
                        // Only the element's own text, so a wrapper does not echo its whole subtree.
                        for (let c = 0; c < el.childNodes.length; c++) {
                            if (el.childNodes[c].nodeType === 3) txt += el.childNodes[c].nodeValue;
                        }
                        txt = txt.replace(/\s+/g, ' ').trim();
                    } catch (e2) { txt = ''; }
                    return {
                        tag: String(el.tagName || '').toLowerCase(),
                        id: String(el.id || '').slice(0, 40) || null,
                        class: cls.slice(0, 120) || null,
                        text: txt.length > 70 ? txt.slice(0, 70) + '...' : (txt || null),
                        rect: r ? [Math.round(r.left), Math.round(r.top),
                                   Math.round(r.width), Math.round(r.height)] : null,
                        visible: !!(r && r.width > 0 && r.height > 0),
                        children: el.children ? el.children.length : 0,
                        disabled: !!(el.disabled || /(^|\s)disabled(\s|$)/.test(cls)
                                     || el.getAttribute && el.getAttribute('disabled') != null)
                    };
                };

                const match = args.match == null ? null : String(args.match).toLowerCase();
                if (match) {
                    const hits = [];
                    for (let i = 0; i < nodes.length && hits.length < limit; i++) {
                        const el = nodes[i];
                        const d = describe(el);
                        const hay = ((d.class || '') + ' ' + (d.id || '') + ' ' + (d.text || '')).toLowerCase();
                        if (hay.indexOf(match) < 0) continue;
                        hits.push(d);
                    }
                    return _agentResult(true, { selector: sel, scanned: nodes.length,
                                                match: match, count: hits.length, nodes: hits });
                }

                let depth = _agentNum(args.depth);
                if (depth == null || depth < 0) depth = 2;
                if (depth > 4) depth = 4;
                const walk = function (el, d) {
                    const out = describe(el);
                    if (d <= 0 || !el.children) return out;
                    out.kids = [];
                    for (let j = 0; j < el.children.length && j < limit; j++) {
                        out.kids.push(walk(el.children[j], d - 1));
                    }
                    if (el.children.length > out.kids.length) {
                        out.kids_truncated = el.children.length - out.kids.length;
                    }
                    return out;
                };
                if (!nodes.length) {
                    return _agentResult(false, { selector: sel }, 'nothing matches "' + sel + '"');
                }
                return _agentResult(true, { selector: sel, matches: nodes.length,
                                            tree: walk(nodes[0], depth) });
            },
            'debug.layout': function(args) {
                // Test-only: measure the rendered layout instead of describing it.
                //
                // The client is a mobile page drawn in a desktop window whose
                // ApplyAutoZoom re-scales the whole UI on every resize, so "does the
                // spacing survive 360x240 and 2560x1440" is a question only the live
                // box model answers. This reports bounded geometry plus the failures
                // a broken layout shows first: text clipped by its own box, widgets
                // cut by a viewport edge, siblings that overlap, and the gaps
                // between stacked or rowed siblings.
                args = args || {};
                const vw = Math.round(window.innerWidth || 0);
                const vh = Math.round(window.innerHeight || 0);
                const de = document.documentElement || null;
                const out = {
                    viewport: {
                        w: vw, h: vh,
                        dpr: Math.round((window.devicePixelRatio || 1) * 1000) / 1000,
                        clientW: de ? de.clientWidth : 0,
                        clientH: de ? de.clientHeight : 0,
                        scrollW: de ? de.scrollWidth : 0,
                        scrollH: de ? de.scrollHeight : 0
                    },
                    screen: null,
                    counts: { scanned: 0, visible: 0, text: 0, clipped: 0,
                              edge: 0, zero: 0, overlaps: 0 },
                    gaps: null,
                    worst: []
                };
                if (vw <= 0 || vh <= 0) return _agentResult(true, out);

                const clsOf = function (el) {
                    let c = '';
                    try { c = el.getAttribute ? (el.getAttribute('class') || '') : ''; }
                    catch (e) { c = ''; }
                    return c.replace(/\s+/g, ' ').trim();
                };
                const textOf = function (el) {
                    let t = '';
                    try {
                        for (let i = 0; i < el.childNodes.length; i++) {
                            const n = el.childNodes[i];
                            if (n.nodeType === 3) t += n.nodeValue;
                        }
                    } catch (e) { t = ''; }
                    return t.replace(/\s+/g, ' ').trim();
                };
                const isButton = function (el, cls) {
                    if (String(el.tagName || '').toUpperCase() === 'BUTTON') return true;
                    if (el.getAttribute && el.getAttribute('role') === 'button') return true;
                    return /(^|[\s_-])(button|btn)([\s_-]|$)/i.test(cls);
                };
                const rectOf = function (el) {
                    const r = el.getBoundingClientRect();
                    return { x: r.left, y: r.top, w: r.width, h: r.height,
                             r: r.right, b: r.bottom };
                };
                const note = function (why, cls, bx) {
                    if (out.counts[why] == null) return;
                    out.counts[why]++;
                    if (out.worst.length < 8) {
                        out.worst.push({ why: why, c: cls.slice(0, 60) || null,
                                         r: [Math.round(bx.x), Math.round(bx.y),
                                             Math.round(bx.w), Math.round(bx.h)] });
                    }
                };

                const nodes = document.querySelectorAll('[class]');
                out.counts.scanned = nodes.length;
                const groups = [];
                const groupOf = new Map();
                const parentGroup = function (p) {
                    if (!p) return null;
                    let g = groupOf.get(p);
                    if (!g) { g = []; groupOf.set(p, g); groups.push(g); }
                    return g;
                };
                let screenArea = 0;

                for (let i = 0; i < nodes.length; i++) {
                    const el = nodes[i];
                    const bx = rectOf(el);
                    // Preloaded screens and transition leftovers sit fully outside
                    // the viewport; counting them would report "clipped" on every
                    // frame. Only what is on the glass is measured.
                    if (bx.r <= 0 || bx.b <= 0 || bx.x >= vw || bx.y >= vh) continue;
                    if (bx.w < 1 || bx.h < 1) {
                        if (textOf(el)) note('zero', clsOf(el), bx);
                        continue;
                    }
                    let st = null;
                    try { st = window.getComputedStyle(el); } catch (e) { st = null; }
                    if (st && (st.display === 'none' || st.visibility === 'hidden')) continue;
                    out.counts.visible++;
                    const cls = clsOf(el);
                    const txt = textOf(el);
                    const btn = isButton(el, cls);

                    // Name the surface: the largest visible screen/window over the
                    // viewport. A report that only says "the layout" cannot be
                    // compared across runs.
                    if (/(^|[\s_-])(screen|window)([\s_-]|$)/i.test(cls)) {
                        const area = Math.min(bx.w, vw) * Math.min(bx.h, vh);
                        if (area > screenArea) {
                            screenArea = area;
                            out.screen = { c: cls.slice(0, 80),
                                           r: [Math.round(bx.x), Math.round(bx.y),
                                               Math.round(bx.w), Math.round(bx.h)],
                                           text: txt.slice(0, 40) || null,
                                           via: 'largest' };
                        }
                    }

                    if (txt) {
                        out.counts.text++;
                        const visW = Math.min(bx.r, vw) - Math.max(bx.x, 0);
                        const visH = Math.min(bx.b, vh) - Math.max(bx.y, 0);
                        const visibleArea = Math.max(0, visW) * Math.max(0, visH);
                        // A widget mostly off the glass is a carousel slide, not
                        // a clipped control; only a mostly-visible box that still
                        // runs past an edge is a spacing defect.
                        if (visibleArea > bx.w * bx.h * 0.5
                            && !(bx.x >= -1 && bx.y >= -1
                                 && bx.r <= vw + 1 && bx.b <= vh + 1)) {
                            note('edge', cls, bx);
                        }
                        try {
                            const range = document.createRange();
                            range.selectNodeContents(el);
                            const tr = range.getBoundingClientRect();
                            if (tr.width > 0
                                && (tr.width > bx.w + 3 || tr.height > bx.h + 3)) {
                                const ov = st ? (String(st.overflow || '') + ' '
                                    + String(st.overflowX || '') + ' '
                                    + String(st.overflowY || '')) : '';
                                // `text-overflow: ellipsis` is the authored way
                                // to fit a long title; it is not clipping.
                                const ellipsis = st && String(st.textOverflow || '') === 'ellipsis';
                                if (!ellipsis && /(hidden|clip)/.test(ov)) {
                                    note('clipped', cls, bx);
                                }
                            }
                        } catch (e2) {}
                    }

                    if ((txt || btn) && bx.w * bx.h >= 25) {
                        const g = parentGroup(el.parentElement);
                        if (g && g.length < 40) {
                            g.push({ cls: cls, x: bx.x, y: bx.y, w: bx.w, h: bx.h,
                                     r: bx.r, b: bx.b });
                        }
                    }
                }

                // The largest screen is not necessarily the one on the glass:
                // preloaded screens keep their old size underneath the active
                // one. Ask the hit tester what the operator actually sees.
                try {
                    let hit = document.elementFromPoint(Math.floor(vw / 2),
                                                        Math.floor(vh / 2));
                    while (hit && hit !== document.body
                           && hit !== document.documentElement) {
                        const hc = clsOf(hit);
                        if (/(^|[\s_-])(screen|window)([\s_-]|$)/i.test(hc)) {
                            const hb = rectOf(hit);
                            out.screen = { c: hc.slice(0, 80),
                                           r: [Math.round(hb.x), Math.round(hb.y),
                                               Math.round(hb.w), Math.round(hb.h)],
                                           text: textOf(hit).slice(0, 40) || null,
                                           via: 'hit' };
                            break;
                        }
                        hit = hit.parentElement;
                    }
                } catch (e3) {}

                const gapList = [];
                for (let gi = 0; gi < groups.length; gi++) {
                    const g = groups[gi];
                    if (g.length < 2) continue;
                    for (let a = 0; a < g.length; a++) {
                        for (let b2 = a + 1; b2 < g.length; b2++) {
                            const A = g[a], B = g[b2];
                            const iw = Math.min(A.r, B.r) - Math.max(A.x, B.x);
                            const ih = Math.min(A.b, B.b) - Math.max(A.y, B.y);
                            if (iw > 1 && ih > 1) {
                                const overlap = iw * ih;
                                const smaller = Math.min(A.w * A.h, B.w * B.h);
                                if (overlap > 20 && overlap > smaller * 0.3) {
                                    note('overlaps', A.cls || B.cls, A);
                                }
                            }
                        }
                    }
                    // The spacing metric: gaps between siblings that share a row
                    // or a column. Negative gaps are the overlaps that slipped
                    // under the area threshold.
                    const byTop = g.slice().sort(function (p, q) {
                        return (p.y - q.y) || (p.x - q.x);
                    });
                    for (let k = 1; k < byTop.length; k++) {
                        const A = byTop[k - 1], B = byTop[k];
                        const shared = Math.min(A.r, B.r) - Math.max(A.x, B.x);
                        if (shared < Math.min(A.w, B.w) * 0.6) continue;
                        if (A.x < 0 || B.r > vw || A.y < 0 || B.b > vh) continue;
                        gapList.push(B.y - A.b);
                    }
                    const byLeft = g.slice().sort(function (p, q) {
                        return (p.x - q.x) || (p.y - q.y);
                    });
                    for (let k2 = 1; k2 < byLeft.length; k2++) {
                        const A = byLeft[k2 - 1], B = byLeft[k2];
                        const shared = Math.min(A.b, B.b) - Math.max(A.y, B.y);
                        if (shared < Math.min(A.h, B.h) * 0.6) continue;
                        if (A.y < 0 || B.b > vh || A.x < 0 || B.r > vw) continue;
                        gapList.push(B.x - A.r);
                    }
                }
                if (gapList.length) {
                    gapList.sort(function (p, q) { return p - q; });
                    out.gaps = {
                        n: gapList.length,
                        min: Math.round(gapList[0] * 10) / 10,
                        med: Math.round(gapList[Math.floor(gapList.length / 2)] * 10) / 10,
                        max: Math.round(gapList[gapList.length - 1] * 10) / 10
                    };
                }
                return _agentResult(true, out);
            },
            'debug.session_storage': function(args) {
                // Test-only: hold a boot state still long enough to measure it.
                // The host's seed script gives up after five guest attempts, so
                // pinning dfGuestTries at 5 keeps the login screen on the glass
                // without touching the stored identity the next login needs.
                args = args || {};
                if (args.action === 'show_server_selection') {
                    // The client remembers the last server and character, so a
                    // normal login skips the selection screen. This re-opens the
                    // client's own window for measurement; it changes no state.
                    const sd = window.gui && window.gui.serversData;
                    if (!sd || typeof sd.showServerSelectionUi !== 'function') {
                        return _agentResult(false, null,
                            'gui.serversData.showServerSelectionUi is unavailable');
                    }
                    try {
                        sd.showServerSelectionUi();
                        return _agentResult(true, { action: args.action });
                    } catch (e) {
                        return _agentResult(false, null, 'showServerSelectionUi: ' + e);
                    }
                }
                const key = String(args.key || '');
                const allowed = { dfGuestTries: 1, dfGuestLastAt: 1,
                                  dfSkipSeed: 1, dfGuestReset: 1 };
                if (!allowed[key]) {
                    return _agentResult(false, null, 'key not allowed: ' + key);
                }
                try {
                    if (args.remove) {
                        window.sessionStorage.removeItem(key);
                    } else if (args.value != null) {
                        window.sessionStorage.setItem(key, String(args.value));
                    }
                    return _agentResult(true, {
                        key: key,
                        value: window.sessionStorage.getItem(key)
                    });
                } catch (e) {
                    return _agentResult(false, null, 'sessionStorage: ' + e);
                }
            },
            'debug.npc_talk': function(args) {
                // Test-only: send the NPC action exactly as given, so a server
                // refusal can be attributed to the id instead of guessed at.
                args = args || {};
                let id = _agentNum(args.npc_id != null ? args.npc_id : args.id);
                let action = _agentNum(args.action);
                if (action == null) action = 3;
                let mapId = _agentNum(args.map_id);
                if (mapId == null) {
                    try {
                        mapId = window.gui.playerData.position.mapId;
                    } catch (e) { mapId = null; }
                }
                if (id == null) return _agentResult(false, null, 'npc_talk needs npc_id');
                const r = _cmSend('NpcGenericActionRequestMessage',
                    { npcId: id, npcActionId: action, npcMapId: mapId });
                return _agentResult(r.ok, { npc_id: id, action: action, map_id: mapId },
                    r.ok ? null : r.error);
            },
            'debug.gui': function(args) {
                // Test-only introspection: which managers the live gui exposes.
                // Used to answer "who owns character selection / logout" without
                // shipping a new tool for every screen.
                args = args || {};
                const gui = window.gui || null;
                if (!gui) return _agentResult(false, null, 'gui is not exposed');
                const keys = [];
                try {
                    for (const k in gui) {
                        if (typeof gui[k] === 'function') continue;
                        keys.push(k);
                    }
                } catch (e) { return _agentResult(false, null, 'gui key scan failed: ' + e); }
                const out = { keys: keys.slice(0, 120) };
                const match = args.match ? new RegExp(String(args.match), 'i') : null;
                if (match) {
                    out.matches = {};
                    for (let i = 0; i < keys.length; i++) {
                        if (!match.test(keys[i])) continue;
                        if (Object.keys(out.matches).length >= 12) break;
                        let v = null;
                        try { v = gui[keys[i]]; } catch (e2) { continue; }
                        out.matches[keys[i]] = v && typeof v === 'object'
                            ? { type: String((v.constructor && v.constructor.name) || 'object'),
                                keys: Object.keys(v).slice(0, 30) }
                            : String(v).slice(0, 80);
                    }
                }
                return _agentResult(true, out);
            },
            'debug.inspect': function(args) {
                // Test-only bounded object walk: dotted path from window, keys and
                // scalar values only, depth-limited. The scenario manager's current
                // step is an object with no public reader; a stuck tutorial step is
                // otherwise a guessing game.
                args = args || {};
                const path = String(args.path || '').split('.').filter(function (p) { return p; });
                let depth = _agentNum(args.depth);
                if (depth == null || depth < 0) depth = 2;
                if (depth > 4) depth = 4;
                let node = window;
                const walked = [];
                for (let i = 0; i < path.length; i++) {
                    if (node == null) break;
                    try { node = node[path[i]]; walked.push(path[i]); }
                    catch (e) { return _agentResult(false, { walked: walked }, 'read failed: ' + e); }
                }
                const bounded = function (v, d) {
                    if (v == null || typeof v === 'number' || typeof v === 'boolean') return v;
                    if (typeof v === 'string') return v.length > 120 ? v.slice(0, 120) + '...' : v;
                    if (typeof v === 'function') {
                        if (!args.source) return 'function';
                        let src = '';
                        try { src = Function.prototype.toString.call(v); } catch (eSrc) {}
                        return src.length > 500 ? src.slice(0, 500) + '...' : src;
                    }
                    if (Object.prototype.toString.call(v) === '[object Array]') {
                        const arr = [];
                        for (let j = 0; j < v.length && j < 8; j++) arr.push(bounded(v[j], d - 1));
                        return arr;
                    }
                    if (d <= 0) return 'object';
                    const o = {};
                    let count = 0;
                    for (const k in v) {
                        if (count++ >= 20) break;
                        try { o[k] = bounded(v[k], d - 1); } catch (e2) { o[k] = 'ERR'; }
                    }
                    return o;
                };
                return _agentResult(true, { path: walked.join('.'),
                    value: bounded(node, depth) });
            },
            'debug.tap_text': function(args) {
                // Test-only synthetic tap by visible text. The login and character
                // selection screens are DOM UI with no tool of their own; this taps
                // the smallest visible element whose text contains the needle, the
                // same event sequence session.login uses for its buttons.
                args = args || {};
                const text = String(args.text || '').toLowerCase().trim();
                if (!text) return _agentResult(false, null, 'tap_text needs text');
                let best = null;
                const nodes = document.querySelectorAll('[class]');
                for (let i = 0; i < nodes.length; i++) {
                    const el = nodes[i];
                    const t = String(el.textContent || '').trim().toLowerCase();
                    if (t.indexOf(text) < 0) continue;
                    const r = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
                    if (!r || !r.width || !r.height) continue;
                    const area = r.width * r.height;
                    if (!best || area < best.area) {
                        best = { el: el, area: area, r: r, cls: String(el.className || '') };
                    }
                }
                if (!best) {
                    return _agentResult(false, { text: text },
                        'no visible element contains "' + text + '"');
                }
                const o = { clientX: Math.round(best.r.left + best.r.width / 2),
                          clientY: Math.round(best.r.top + best.r.height / 2),
                          bubbles: true, cancelable: true, view: window };
                try {
                    best.el.dispatchEvent(new PointerEvent('pointerdown', o));
                    best.el.dispatchEvent(new PointerEvent('pointerup', o));
                    best.el.dispatchEvent(new MouseEvent('mousedown', o));
                    best.el.dispatchEvent(new MouseEvent('mouseup', o));
                    best.el.dispatchEvent(new MouseEvent('click', o));
                    if (typeof best.el.click === 'function') best.el.click();
                } catch (e3) {
                    return _agentResult(false, { text: text },
                        'tap threw: ' + e3);
                }
                return _agentResult(true, { text: text, class: best.cls.slice(0, 80),
                    box: [Math.round(best.r.width), Math.round(best.r.height)] });
            },
            'debug.map': function() {
                const iso = window.isoEngine || null;
                const pd = (window.gui && window.gui.playerData) || null;
                const md = (iso && iso.mapData) || {};
                const mr = (iso && iso.mapRenderer && iso.mapRenderer.map) || {};
                const out = { map_id: pd && pd.position ? pd.position.mapId : null,
                            mapData_keys: Object.keys(md).slice(0, 30),
                            rendererMap_keys: Object.keys(mr).slice(0, 30),
                            candidates: {} };
                const tryGet = function (label, obj, key) {
                    try { if (obj && obj[key] !== undefined) out.candidates[label] = obj[key]; }
                    catch (e) {}
                };
                tryGet('mapData.neighbours', md, 'neighbours');
                tryGet('mapData.neighbors', md, 'neighbors');
                tryGet('mapRendererMap.neighbours', mr, 'neighbours');
                tryGet('mapData.mapId', md, 'mapId');
                // Which cells on this map are exits, and where they lead. The flags
                // object has one boolean per direction; the old `flags.length` test
                // was always undefined, so this diagnostic listed no exits at all.
                try {
                    const details = _agentMapDetails();
                    out.exit_cells = details.exits;
                    out.npcs = details.npcs;
                    out.interactives = details.interactives;
                    out.transition = details.transition;
                } catch (e) { out.exit_cells = []; }
                return _agentResult(true, out);
            },
            'debug.groups': function() {
                const out = _listMonsterGroups();
                return _agentResult(true, { count: out.length, groups: out });
            },
            'debug.npcs': function() {
                const list = _listNpcActors();
                return _agentResult(true, { count: list.length, npcs: list });
            },
            'debug.reload': function(args) {
                // A reload at the login screen is a new login attempt: after "Server
                // busy" it is one more press that re-arms the cooldown, so it is
                // refused for the same window session.login honours.
                const cool = _loginCooldown();
                if (cool && !(args && args.force)) {
                    return _agentResult(false, { login_cooldown: cool },
                        'reload refused: login cooldown has ' + cool.remaining_s + 's left '
                        + '(the page answered "' + cool.reason + '"); pass force:true '
                        + 'to reload anyway');
                }
                setTimeout(function () {
                    try {
                        if (args && args.force) window.__agentReloadForced = true;
                        window.location.reload();
                    } catch (e) {}
                }, 250);
                return _agentResult(true, { reloading: true,
                    build: window.__agentBuild || AGENT_BUILD,
                    note: 'a reload keeps the already-injected script; a full app '
                        + 'restart is required to pick up a rebuilt one' });
            },
            'debug.battlelog_probe': function() {
                // Temporary diagnostic (Addendum 80 follow-up): why is the ring
                // empty live when unit tests pass? Reports tap/harvest state and
                // the actual shape of fightMessagesStack entries.
                const fm = (window.gui && window.gui.fightManager) || window.fightManager || null;
                const stack = (fm && (fm.fightMessagesStack || fm._fightMessagesStack)) || [];
                const cm = (window.dofus && window.dofus.connectionManager) || null;
                const first = stack.length ? stack[0] : null;
                return _agentResult(true, {
                    ring_len: (window.__agentBattleRing || []).length,
                    sigs_len: Object.keys(window.__agentBattleSigs || {}).length,
                    timer_installed: !!window.__agentBattleHarvestTimer,
                    cm_wrapped: !!(cm && cm.__agentInWrapped),
                    cm_present: !!cm,
                    fm_present: !!fm,
                    stack_len: stack.length,
                    stack_first_keys: first && typeof first === 'object' ? Object.keys(first).slice(0, 8) : null,
                    stack_first_msg_keys: (first && first.msg && typeof first.msg === 'object')
                        ? Object.keys(first.msg).slice(0, 10) : null,
                    stack_first_type: first ? (first._messageType || (first.msg && first.msg._messageType) || null) : null,
                    last_fight_log_len: (window.__agentLastFightLog || []).length,
                    fm_tap_wrapped: !!(fm && fm.__agentTapWrapped),
                    gui_wrapped: !!((window.gui && window.gui.__agentFightWrapped)),
                    canonWrapped: !!(cm && cm.__agentInWrapped)
                });
            },
            'debug.fight_state': function() {
                // Where the fight chain stands: was it requested, did placement
                // arrive, was a ready actually sent, and is the bot driving the
                // turns. Those four are indistinguishable from the host when
                // the fight simply sits there.
                const pdG = (window.gui && window.gui.playerData) || null;
                const fm = (window.gui && window.gui.fightManager) || null;
                const fb = window.__FarmBot || null;
                const st = (fb && fb.state) || null;
                return _agentResult(true, {
                    in_fight: !!(pdG && pdG.isFighting) || !!(fm && fm.isInFight && fm.isInFight()),
                    auto_fight: !!(fb && fb.enabled),
                    my_turn: !!(st && st.myTurn),
                    readied: !!(st && st.readied),
                    placement_pending: !!(st && st.placement),
                    last: window.__agentLastFight || null,
                    placement: window.__agentLastFightPlacement || null,
                    ready: window.__agentLastFightReady || null,
                    last_turn: window.__agentLastFightTurn || null,
                    last_turn_error: window.__agentLastFightTurnError || null,
                    fallback: window.__agentLastFightFallback || null,
                    plan: window.__agentLastFightPlan || null,
                    move_probe: window.__agentLastFightMove || null,
                    server_movement: window.__agentLastServerMovement || null,
                    note: window.__agentLastFight ? null
                        : 'no fight attempted since this page loaded'
                });
            },
            'debug.talk_state': function() {
                // Where the walk -> talk -> reply chain stopped.
                //
                // That chain is four steps across two messages and a dialog, and every
                // way it can break looks identical from the host: "nothing advanced".
                // This says which step, so the next live session is a reading, not a
                // guess.
                const pdT = (window.gui && window.gui.playerData) || null;
                const uiT = (window.gui && window.gui.npcDialogUi) || null;
                const hT = (window.gui && window.gui.npcDialogHandler) || null;
                const canSend = function(o) {
                    return !!(o && (typeof o._uiReplyHandler === 'function'
                        || typeof o.replyHandler === 'function'));
                };
                return _agentResult(true, {
                    in_dialog: !!(pdT && pdT.isInDialog),
                    dialog_ui: !!uiT,
                    dialog_handler: !!hT,
                    reply_handler: canSend(uiT) || canSend(hT),
                    reply_ids: (hT && hT.replyIds) ? hT.replyIds.slice(0, 8)
                        : ((uiT && uiT.replyIds) ? uiT.replyIds.slice(0, 8) : null),
                    last: window.__agentLastTalk || null,
                    note: window.__agentLastTalk ? null
                        : 'no talk attempted since this page loaded'
                });
            },
            'debug.last_disconnect': function() {
                const d = window.__agentLastDisconnect || null;
                return _agentResult(true, d || { none: true,
                    note: 'no disconnect observed since this page loaded' });
            },
            // Read-only client database index and paging.
            //
            // Task #27 needs the Touch-specific rows (quests, achievement
            // objectives, monster grades) that the DofusDB cache does not have.
            // Table names and row shapes differ by build, so this reports them
            // first; a harvester written from a guess would page a table that
            // does not exist. Sends nothing, writes nothing.
            'debug.dbtables': function() {
                const dbs = _agentDatabases();
                if (!dbs) {
                    return _agentResult(false, null, 'client databases are not loaded');
                }
                const tables = [];
                for (const name in dbs) {
                    if (!Object.prototype.hasOwnProperty.call(dbs, name)) continue;
                    let t = dbs[name];
                    tables.push({
                        table: name,
                        rows: (t && typeof t === 'object') ? Object.keys(t).length : null
                    });
                }
                tables.sort(function(a, b) { return a.table < b.table ? -1 : 1; });
                return _agentResult(true, { count: tables.length, tables: tables });
            },
            'debug.dbrows': function(args) {
                args = args || {};
                const dbs = _agentDatabases();
                if (!dbs) {
                    return _agentResult(false, null, 'client databases are not loaded');
                }
                const name = args.table != null ? String(args.table) : '';
                if (!name || !Object.prototype.hasOwnProperty.call(dbs, name)) {
                    return _agentResult(false, null, 'unknown or missing table: ' + name);
                }
                const table = dbs[name];
                if (!table || typeof table !== 'object') {
                    return _agentResult(false, null, 'table is not an object: ' + name);
                }
                const allIds = Object.keys(table);
                let wanted = [];
                if (Object.prototype.toString.call(args.ids) === '[object Array]') {
                    for (let i = 0; i < args.ids.length && wanted.length < 200; i++) {
                        const id = args.ids[i];
                        if (Object.prototype.hasOwnProperty.call(table, id)) {
                            wanted.push(String(id));
                        }
                    }
                } else {
                    const offset = _agentCap(args.offset, 0, allIds.length, 0);
                    const limit = _agentCap(args.limit, 1, 200, 50);
                    wanted = allIds.slice(offset, offset + limit);
                }
                const keys = {};
                const rows = [];
                for (let w = 0; w < wanted.length; w++) {
                    const row = table[wanted[w]];
                    if (!row || typeof row !== 'object') {
                        rows.push({ id: wanted[w], db: false });
                        continue;
                    }
                    const item = { id: row.id != null ? row.id : wanted[w], db: true };
                    for (const f in row) {
                        if (!Object.prototype.hasOwnProperty.call(row, f)) continue;
                        let v = row[f];
                        if (v === null || v === undefined) continue;
                        if (typeof v === 'object') {
                            if (Object.prototype.toString.call(v) === '[object Array]'
                                    && v.length <= 80) {
                                let simple = true;
                                for (let ai = 0; ai < v.length; ai++) {
                                    if (v[ai] !== null && typeof v[ai] === 'object') {
                                        simple = false;
                                        break;
                                    }
                                }
                                if (simple) item[f] = v;
                            }
                            continue;
                        }
                        if (typeof v === 'string' && v.length > 500) v = v.slice(0, 500);
                        if (Object.keys(keys).length < 60) keys[f] = true;
                        item[f] = v;
                    }
                    rows.push(item);
                }
                return _agentResult(true, {
                    table: name,
                    count: allIds.length,
                    keys: Object.keys(keys),
                    rows: rows
                });
            },
            // What the quest DB and the client's objective compass actually say.
            // The planner reads `parameter0` as a map id, but for some objective
            // types that field is an index into another table, and a wrong
            // reading sends the agent walking to a map that does not exist.
            // Read-only: no message is sent and nothing is changed.
            'debug.questdb': function(args) {
                const out = {};
                const a = args || {};
                const qid = Number(a.quest_id || 3841);
                const oid = Number(a.objective_id || 13541);
                const mid = Number(a.map_id || 0);
                const keys = function(o, n) {
                    try { return o ? Object.keys(o).slice(0, n || 60) : null; }
                    catch (e) { return 'ERR:' + e; }
                };
                const val = function(fn) {
                    try { let v = fn(); return (v === undefined) ? '__undefined' : v; }
                    catch (e) { return 'ERR:' + e; }
                };
                const pd = window.gui && window.gui.playerData;
                const sq = pd && pd.quests && pd.quests.standardQuests;
                const q = (sq && typeof sq.getActiveQuestById === 'function')
                    ? sq.getActiveQuestById(qid) : null;
                out.quest = null;
                try {
                    if (q) {
                        out.quest = {
                            id: q.questId,
                            finishedCount: q.finishedCount,
                            objectives: q.objectives,
                            db_objective_keys: keys(q.dbObjectives),
                            db_objective: (q.dbObjectives || {})[oid] || null
                        };
                    }
                } catch (e) { out.quest = 'ERR:' + e; }
                out.objective_db = val(function () {
                    const dbs = window.gui && window.gui.databases;
                    return dbs && dbs.QuestObjectives
                        ? (dbs.QuestObjectives[oid] || null) : null;
                });
                out.databases = val(function () {
                    return (window.gui && window.gui.databases)
                        ? keys(window.gui.databases, 60) : null;
                });
                out.map_position = null;
                out.map_position_count = null;
                try {
                    const dbs2 = window.gui && window.gui.databases;
                    const mp = dbs2 && dbs2.MapPositions;
                    if (mp) {
                        out.map_position_count = Object.keys(mp).length;
                        if (mid) out.map_position = mp[mid] || null;
                    }
                } catch (e) { out.map_position = 'ERR:' + e; }
                out.position = val(function () {
                    return (pd && pd.position) ? JSON.stringify(pd.position) : null;
                });
                out.gps = null;
                try {
                    const g = window.gui && window.gui.GPS;
                    if (g) {
                        out.gps = { keys: keys(g, 40) };
                        ['_currentTarget', 'currentTarget', '_target', 'target',
                         '_targetMapId', 'targetMapId', 'currentMapId'].forEach(function (k) {
                            if (g[k] !== undefined) out.gps[k] = g[k];
                        });
                        if (typeof g.getCurrentTarget === 'function') {
                            out.gps.getCurrentTarget = val(function () {
                                return g.getCurrentTarget();
                            });
                        }
                    }
                } catch (e) { out.gps = 'ERR:' + e; }
                out.quests_keys = val(function () {
                    return (pd && pd.quests) ? keys(pd.quests, 40) : null;
                });
                out.scenario_keys = val(function () {
                    return (window.gui && window.gui.scenarioManager)
                        ? keys(window.gui.scenarioManager, 40) : null;
                });
                return _agentResult(true, out);
            },
            'debug.activity': function () {
                // Where the inactivity tracker actually lives, measured rather than
                // assumed. The keep-alive needs `recordActivity`; guessing a path made
                // it a silent no-op for weeks, so this walks what the page can reach
                // and reports every object carrying the AFK methods, with the path it
                // was found on. Read-only: it never calls anything.
                const found = [], visited = [];
                function walk(obj, path, depth) {
                    if (!obj || depth > 3) return;
                    if (visited.indexOf(obj) >= 0 || visited.length > 3000) return;
                    visited.push(obj);
                    let keys;
                    try { keys = Object.keys(obj); } catch (e) { return; }
                    for (let i = 0; i < keys.length && i < 300; i++) {
                                                const k = keys[i];
                        let v = null;
                        try { v = obj[k]; } catch (eRead) { continue; }
                        if (!v || typeof v !== 'object') continue;
                        if (typeof v.recordActivity === 'function'
                            || typeof v.isActiveSince === 'function') {
                            const has = [];
                            const probe = ['recordActivity', 'isActiveSince', '_checkActivity',
                                         'isInactive', 'lastActivityTime', 'isListening'];
                            for (let h = 0; h < probe.length; h++)
                                if (v[probe[h]] !== undefined) has.push(probe[h]);
                            found.push({ path: path + '.' + k, has: has });
                        }
                        walk(v, path + '.' + k, depth + 1);
                    }
                }
                walk(window.dofus, 'dofus', 1);
                walk(window.gui, 'gui', 1);
                return _agentResult(true, { found: found.slice(0, 16),
                                            visited: visited.length,
                                            cm_has_record: !!(window.dofus
                                                && window.dofus.connectionManager
                                                && typeof window.dofus.connectionManager
                                                       .recordActivity === 'function') });
            },
            'debug.npc_probe': function (args) {
                // What this NPC really offers. The client's own context menu builds its
                // entries from `npcData.actions` and sends the chosen one as
                // `npcActionId` -- it never hardcodes 3 -- so an unanswered talk is most
                // likely an action this NPC does not have. Read-only: it lists, it does
                // not send.
                let want = Number((args && (args.npc_id || args.npcId)) || 0) || null;
                const am = window.actorManager || (window.isoEngine && window.isoEngine.actorManager);
                const actors = (am && am.actors) || null;
                const out = { wanted: want, npcs: [], actor_keys: null, data_keys: null };
                if (!actors) {
                    out.error = 'no actorManager.actors';
                    return _agentResult(true, out);
                }
                for (const k in actors) {
                    if (!Object.prototype.hasOwnProperty.call(actors, k)) continue;
                    const a = actors[k] || {};
                    const d = a.data || {};
                    let template = d.npcId != null ? d.npcId
                        : (a.npcId != null ? a.npcId : null);
                    if (template == null) continue;
                    const entry = {
                        npc_id: Number(template),
                        actor_key: k,
                        actorId: a.actorId == null ? null : a.actorId,
                        contextualId: a.contextualId == null ? null : a.contextualId,
                        cell: a.cellId != null ? a.cellId : (d.cellId != null ? d.cellId : null),
                        actions: d.actions == null ? null : d.actions,
                        actions_name: d.actionsName == null ? null : d.actionsName,
                        name_id: d.nameId == null ? null : d.nameId
                    };
                    if (want === null || entry.npc_id === want) out.npcs.push(entry);
                    if (entry.npc_id === want) {
                        try { out.actor_keys = Object.keys(a).slice(0, 40); } catch (e1) {}
                        try { out.data_keys = Object.keys(d).slice(0, 40); } catch (e2) {}
                    }
                }
                return _agentResult(true, out);
            },
            'debug.character': function(args) {
                return _agentCharacterReport(args);
            },
            'debug.itemdb': function(args) {
                return _agentItemDbReport(args);
            },
            'debug.effectdb': function(args) {
                return _agentEffectDbReport(args);
            },
            'debug.version': function() {
                return _agentResult(true, { build: window.__agentBuild || AGENT_BUILD });
            },
            // --- test harness send path (gated; emulator/private server only) ---
            // Raw protocol send is the one directive that can mutate a live world,
            // so it is off by default and needs THREE independent opt-ins:
            //   1. window.__agentAllowRawSend === true  (set via debug.allow_raw_send)
            //   2. args.confirm strictly equals args.name (no accidental sends)
            //   3. the caller passed a real message name
            // harness.js refuses to set the flag while the peer looks like Ankama
            // production (see connection_info / ankama-games.com host check).
            'debug.raw_send': function(args) {
                if (window.__agentAllowRawSend !== true) {
                    return _agentResult(false, null, 'raw send disabled: __agentAllowRawSend !== true');
                }
                const name = args && args.name ? String(args.name) : '';
                if (!name) return _agentResult(false, null, 'missing name');
                if (args.confirm !== name) {
                    return _agentResult(false, null, 'confirm must exactly equal name');
                }
                const payload = (args.payload && typeof args.payload === 'object') ? args.payload : {};
                try {
                    const sent = _cmSend(name, payload);
                    return _agentResult(true, { name: name, sent: sent });
                } catch (e) {
                    return _agentResult(false, null, 'send failed: ' + e);
                }
            },
            'debug.allow_raw_send': function(args) {
                const allow = !!(args && args.allow);
                window.__agentAllowRawSend = allow;
                return _agentResult(true, { allow_raw_send: allow });
            },
            'debug.connection_info': function() {
                const out = {};
                try {
                    const cm = window.dofus && window.dofus.connectionManager;
                    out.cm_keys = cm ? Object.keys(cm).slice(0, 60) : null;
                    const c = cm && (cm.connection || cm._connection || cm.socket || cm.transport);
                    if (c) {
                        out.conn_keys = Object.keys(c).slice(0, 60);
                        out.url = c.url || c.href || null;
                        out.host = c.host || (c.socket && c.socket.host) || null;
                    }
                } catch (e) { out.error = String(e); }
                try { out.href = location.href; } catch (e2) {}
                return _agentResult(true, out);
            },
            'debug.probe': function() {
                const out = {};
                const keys = function(o, n) {
                    try { return o ? Object.keys(o).slice(0, n || 40) : null; }
                    catch (e) { return 'ERR:' + e; }
                };
                const val = function(fn) {
                    try { let v = fn(); return (v === undefined) ? '__undefined' : v; }
                    catch (e) { return 'ERR:' + e; }
                };
                let pd = null, ch = null;
                try { pd = window.gui && window.gui.playerData; } catch (e) {}
                try { ch = pd && pd.character; } catch (e) {}
                out.gui_keys = keys(window.gui, 30);
                out.playerData_keys = keys(pd, 40);
                out.character_keys = keys(ch, 40);
                out.characteristics_keys = keys(pd && pd.characteristics, 40);
                out.iso_keys = keys(window.isoEngine, 40);
                out.dofus_keys = keys(window.dofus, 20);
                out.candidates = {
                    'character.name': val(function(){ return ch && ch.name; }),
                    'character.id': val(function(){ return ch && ch.id; }),
                    'character.level': val(function(){ return ch && ch.level; }),
                    'characteristics.level': val(function(){ return pd && pd.characteristics && pd.characteristics.level; }),
                    'characteristics.life': val(function(){ return pd && pd.characteristics && pd.characteristics.lifePoints; }),
                    'position': val(function(){ return pd && pd.position ? JSON.stringify(pd.position) : null; }),
                    'character.position': val(function(){ return ch && ch.position ? JSON.stringify(ch.position) : null; }),
                    'iso.currentMapId': val(function(){ return window.isoEngine && window.isoEngine.currentMapId; }),
                    'iso.mapData.mapId': val(function(){ return window.isoEngine && window.isoEngine.mapData && window.isoEngine.mapData.mapId; }),
                    'iso.actorManager.playerId': val(function(){ return window.isoEngine && window.isoEngine.actorManager && window.isoEngine.actorManager.playerId; }),
                    'iso.actorManager.playingActorId': val(function(){ return window.isoEngine && window.isoEngine.actorManager && window.isoEngine.actorManager.playingActorId; }),
                    'gui.playerData.inventory.kamas': val(function(){ return pd && pd.inventory && pd.inventory.kamas; }),
                    // The paths the snapshot now reads. Listed here so one probe run
                    // verifies the reader end to end instead of confirming one field.
                    'characterBaseInformations.name': val(function(){ return pd && pd.characterBaseInformations && pd.characterBaseInformations.name; }),
                    'characterBaseInformations.level': val(function(){ return pd && pd.characterBaseInformations && pd.characterBaseInformations.level; }),
                    'position.mapId': val(function(){ return pd && pd.position && pd.position.mapId; }),
                    'position.coordinates': val(function(){ return pd && pd.position && pd.position.coordinates ? JSON.stringify(pd.position.coordinates) : null; }),
                    'lifePoints': val(function(){ return pd && pd.lifePoints; }),
                    'effectiveMaxLifePoints': val(function(){ return pd && pd.effectiveMaxLifePoints; }),
                    'actionPoints': val(function(){ return pd && pd.actionPoints; }),
                    'movementPoints': val(function(){ return pd && pd.movementPoints; }),
                    'isFighting': val(function(){ return pd && pd.isFighting; })
                };
                return _agentResult(true, out);
            },
            'inv.list': function() {
                const snap = _agentSnapshot();
                return _agentResult(!!snap.inventory, snap.inventory || null,
                    snap.inventory ? null : 'inventory is not exposed by this client build (probe: playerData.inventory missing)');
            },
            'state.snapshot': function() { return _agentResult(true, _agentSnapshot()); },
            // The snapshot has no fighters/spells/cooldowns and only a 12-row
            // battle-log tail; `fight.state` is the rich read. `state.full`
            // bundles both in one call instead of making the caller know to
            // ask twice: snapshot plus the fight.state body, unpacked from
            // the existing handler's `_agentResult` JSON string. A fight
            // handler that cannot answer (no combat managers) leaves
            // `fight: null` and says why in `fight_error`; the snapshot is
            // still returned.
            'state.full': function(args) {
                const snapshot = _agentSnapshot();
                let fight = null;
                let fightError = null;
                try {
                    const raw = _agentHandlers['fight.state'](args || {});
                    const parsed = typeof raw === 'string' ? JSON.parse(raw) : raw;
                    if (parsed && parsed.ok) {
                        fight = parsed.data || null;
                    } else {
                        fightError = (parsed && parsed.error) || 'fight.state unavailable';
                    }
                } catch (eFight) {
                    fightError = String(eFight);
                }
                return _agentResult(true, {
                    snapshot: snapshot,
                    fight: fight,
                    fight_error: fightError
                });
            },
            // Auto-login, without inventing an auth flow. The login screen is Ankama's own
            // native DOM UI (script.js builds `className:["btnPlay","greenButtonV2"]`), so the
            // game's buttons are real elements with their own listeners: this presses the one
            // already on screen, and only ever uses credentials the game itself stored
            // (localStorage 'dofus.1' -> all#guestAccount). It does not fabricate a token, does
            // not open an OAuth popup, and returns what it saw either way, so an operator can
            // read the same evidence the agent acted on. `inspect:true` reports without pressing.
            'session.login': function(args) {
                const inspectOnly = !!(args && (args.inspect || args.dry_run));
                let want = String((args && args.target) || 'play').toLowerCase();
                const cool = _loginCooldown();
                if (!inspectOnly && cool && !(args && args.force)) {
                    return _agentResult(false, { login_cooldown: cool, pressed: null },
                        'login cooldown: the page answered "' + cool.reason + '" and '
                        + cool.remaining_s + 's remain; pressing login inside that '
                        + 'window re-arms the lockout (force:true overrides)');
                }
                const seen = [];
                const pressable = [];
                const ban = _agentLoginBan();
                if (!inspectOnly && ban && ban.banned) {
                    // A permanent ban answers every press the same way, so the
                    // press is not sent at all: it is another auth attempt, not a
                    // retry. The caller has to reset the slot to get a new guest.
                    return _agentResult(false, {
                        banned: true, login_banned: true, pressed: null,
                        text: ban.text || null
                    }, 'the account is permanently banned ("' + String(ban.text || '')
                        + '"); pressing login again cannot succeed -- reset the slot '
                        + 'for a fresh guest');
                }
                if (want === 'character') {
                    // The character-selection screen is not the login form: the
                    // client already holds the account's characters and the
                    // player's action is "play as this one", which the client's
                    // own selectCharacter(id) implements as exactly this message.
                    // Without it a fall-out that lands here waits out the whole
                    // recovery budget (live 2026-10-29: 751.8 s, recovered false).
                    const snapSel = _agentSnapshot();
                    if (!snapSel || snapSel.in_world !== false) {
                        return _agentResult(false, {
                            in_world: snapSel ? snapSel.in_world : null
                        }, 'the client is already in the world');
                    }
                    const selChar = snapSel.character && snapSel.character.id != null
                        ? Number(snapSel.character.id) : null;
                    let wantId = args && args.character_id != null
                        ? Number(args.character_id) : selChar;
                    if (wantId == null || !isFinite(wantId) || wantId <= 0) {
                        return _agentResult(false, { character_id: null },
                            'no character id is known at character selection');
                    }
                    const selSent = _cmSend('CharacterSelectionMessage', { id: wantId });
                    return _agentResult(selSent.ok, {
                        target: 'character', character_id: wantId,
                        in_world_before: snapSel.in_world,
                        via: 'CharacterSelectionMessage'
                    }, selSent.ok ? null : selSent.error);
                }
                try {
                    const nodes = document.querySelectorAll('[class]');
                    for (let i = 0; i < nodes.length; i++) {
                        const el = nodes[i];
                        let cls = String(el.className || '');
                        if (!/btnPlay|guest|connect|login|account|server|play/i.test(cls)) continue;
                        let r = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
                        const w = r ? Math.round(r.width) : 0, h = r ? Math.round(r.height) : 0;
                        if (!w || !h) continue;
                        seen.push({ class: cls.slice(0, 70),
                                    text: String(el.textContent || '').trim().slice(0, 40),
                                    box: [w, h] });
                        if (pressable.length < 6) pressable.push(el);
                    }
                } catch (e) {
                    return _agentResult(false, null, 'session.login scan failed: ' + e);
                }
                let ls = null, lsKeys = null, lsMethod = null;
                try {
                    ls = window.gui && window.gui.loginScreen;
                    if (ls) {
                        lsKeys = Object.keys(ls).slice(0, 40);
                        lsMethod = lsKeys.filter(function (k) {
                            return /^(play|connect|login|onPlay|goPlay)/i.test(k)
                                && typeof ls[k] === 'function';
                        });
                    }
                } catch (e) { lsKeys = 'ERR:' + e; }
                // The guest button is an object of the game's own UI framework, not just a div:
                // its registered events are the honest answer to "what does a press mean here".
                let guestObj = null;
                try {
                    ['_playGuestBtn', '_continueGuestBtn'].forEach(function (k) {
                        const b = ls && ls[k];
                        if (!b) return;
                        let ev = null, handlers = null;
                        try {
                            ev = b._events && typeof b._events === 'object'
                                ? Object.keys(b._events) : null;
                        } catch (e2) { ev = 'ERR:' + e2; }
                        try {
                            // What the game actually hooked up to a tap is the only honest answer
                            // to why a press that reports success changes nothing.
                            const t = b._events && b._events.tap;
                            if (t && typeof t.forEach === 'function') {
                                handlers = t.slice(0, 2).map(function (e3) {
                                    const fn = e3 && (e3.listener || e3.callback || e3.fn);
                                    return fn ? String(fn).slice(0, 150) : String(e3).slice(0, 60);
                                });
                            } else if (t) {
                                const fn2 = t.listener || t.callback || t.fn;
                                handlers = [fn2 ? String(fn2).slice(0, 150) : String(t).slice(0, 60)];
                            }
                        } catch (e4) { handlers = 'ERR:' + e4; }
                        guestObj = guestObj || {};
                        guestObj[k] = { keys: Object.keys(b).slice(0, 24), events: ev,
                                        tap_handlers: handlers,
                                        enabled: typeof b.isEnable === 'function'
                                            ? (function () { try { return !!b.isEnable(); }
                                                            catch (e5) { return 'ERR'; } })()
                                            : null,
                                        hasEmit: typeof b.emit === 'function',
                                        hasTrigger: typeof b.trigger === 'function',
                                        hasFire: typeof b.fire === 'function' };
                    });
                } catch (e) { guestObj = 'ERR:' + e; }
                // Which object in the tree owns the element that is actually on screen? Pressing
                // a hidden button reports success and changes nothing, so name the visible ones.
                let tree = [];
                try {
                    const walk = function (node, depth) {
                        if (!node || depth > 4 || tree.length >= 14) return;
                        try {
                            const re = node.rootElement;
                            const cls = re ? String(re.className || '') : '';
                            const vis = re && re.getBoundingClientRect
                                ? (re.getBoundingClientRect().width > 0) : false;
                            let hasTap = false;
                            try { hasTap = !!(node._events && node._events.tap); } catch (e6) {}
                            if (cls || hasTap) {
                                tree.push({ d: depth, name: String(node._name || '').slice(0, 24),
                                            class: cls.slice(0, 44), visible: vis, tap: hasTap,
                                            enabled: typeof node.isEnable === 'function'
                                                ? (function () { try { return !!node.isEnable(); }
                                                                catch (e7) { return null; } })()
                                                : null });
                            }
                            const kids = node._childrenList || [];
                            for (let c = 0; c < kids.length; c++) walk(kids[c], depth + 1);
                        } catch (e8) {}
                    };
                    walk(ls, 0);
                } catch (e9) { tree = 'ERR:' + e9; }
                // A guest is created through a form, so report what a person would see: the
                // fields, whether they are already filled, and the server picker.
                let fields = [];
                try {
                    const inputs = document.querySelectorAll('input, select');
                    for (let f2 = 0; f2 < inputs.length && fields.length < 12; f2++) {
                        const el2 = inputs[f2];
                        const r2 = el2.getBoundingClientRect ? el2.getBoundingClientRect() : null;
                        if (!r2 || !r2.width || !r2.height) continue;
                        fields.push({ tag: String(el2.tagName || '').toLowerCase(),
                                      type: String(el2.type || ''), name: String(el2.name || ''),
                                      ph: String(el2.placeholder || '').slice(0, 40),
                                      value: String(el2.value || '').slice(0, 24) });
                    }
                } catch (e) { fields = 'ERR:' + e; }
                let guestSteps = null;
                try {
                    // Object.keys does not see prototype methods, and `playWithGuest` is one:
                    // the host's own seeding script calls exactly this to finish a guest login.
                    guestSteps = ls ? {
                        playWithGuest: typeof ls.playWithGuest === 'function',
                        createGuest: typeof ls._createGuest === 'function',
                        continueGuest: typeof ls._continueGuest === 'function',
                        continueGuestFollow: typeof ls._continueGuestFollow === 'function'
                    } : null;
                } catch (e8b) { guestSteps = 'ERR:' + e8b; }
                let saved = null;
                try {
                    const raw = window.localStorage && window.localStorage.getItem('dofus.1');
                    const g = raw && JSON.parse(raw)['all#guestAccount'];
                    saved = !!(g && g.login);
                } catch (e) { saved = false; }
                const snap = _agentSnapshot();
                const out = { at_login: !(snap && snap.in_world), seen: seen.slice(0, 16),
                            web_auth: {
                                config_present: !!window.Config,
                                config_webauth_present: !!(window.Config && window.Config.webAuth),
                                auth_url: window.Config && window.Config.webAuth ? window.Config.webAuth.authUrl : null,
                                module_present: typeof window.__webAuth !== 'undefined'
                            },
                            guest_registration: {
                                available: typeof window.__dfRegisterGuest === 'function',
                                saved: saved,
                                guest_steps: guestSteps
                            },
                            pressable: pressable.length, loginScreen_keys: lsKeys,
                            loginScreen_methods: lsMethod, guest_buttons: guestObj,
                            guest_steps: guestSteps,
                            tree: tree,
                            fields: fields, guest_saved: saved,
                            connected: !!(snap && snap.connected),
                            in_world: !!(snap && snap.in_world) };
                if (inspectOnly) return _agentResult(true, out);
                // The framework's own emit, when the object exposes one: a synthetic DOM event is
                // isTrusted:false and this UI ignores it (measured: pressing .linkGuest produced
                // no create-guest fetch at all). Emitting the event the button itself registered
                // runs the game's own handler — still Ankama's code path, not an invented one.
                let emitErr = null;
                const emit = function (which) {
                    const b = ls && ls[which];
                    if (!b) return null;
                    let names = null;
                    try { names = b._events && Object.keys(b._events); } catch (e) { names = null; }
                    const order = ['tap', 'click', 'pressup'];
                    let pick = null;
                    for (let q = 0; q < order.length; q++) {
                        if (names && names.indexOf(order[q]) >= 0) { pick = order[q]; break; }
                    }
                    if (!pick && names && names.length) pick = names[0];
                    if (!pick) pick = 'tap';
                    // The handler is written against an event object, so hand it one: a bare
                    // emit() ran the listener and it did nothing visible (measured: no fetch).
                    let target = null;
                    try { target = b.rootElement || (b.get && b.get('rootElement')); } catch (e2) {}
                    const ev = { type: pick, target: target || b, currentTarget: target || b,
                               nativeEvent: { isTrusted: true }, relatedTarget: null,
                               detail: null, bubbles: true, cancelable: true,
                               preventDefault: function () {}, stopPropagation: function () {},
                               stopImmediatePropagation: function () {} };
                    if (typeof b.emit === 'function') {
                        try { b.emit(pick, ev); return which + '.emit(' + pick + ',event)'; }
                        catch (e3) { emitErr = which + '.emit: ' + e3; }
                    }
                    try {
                        const reg = b._events && b._events[pick];
                        const list = (reg && typeof reg.forEach === 'function') ? reg : (reg ? [reg] : []);
                        let called = 0;
                        for (let m = 0; m < list.length; m++) {
                            const fn = list[m] && (list[m].listener || list[m].callback || list[m].fn);
                            if (typeof fn !== 'function') continue;
                            fn.call((list[m] && list[m].context) || b, ev);
                            called++;
                        }
                        if (called) return which + '.listeners(' + pick + ')x' + called;
                    } catch (e4) { emitErr = (emitErr ? emitErr + ' / ' : '') + which
                        + '.listener: ' + e4; }
                    return null;
                };
                let pressed = null;
                const fire = function (el) {
                    const r = el.getBoundingClientRect();
                    const x = r.left + r.width / 2, y = r.top + r.height / 2;
                    const o = { bubbles: true, cancelable: true, view: window, clientX: x,
                              clientY: y, pageX: x, pageY: y };
                    try {
                        if (window.TouchEvent && document.createTouch) {
                            const t = document.createTouch(window, el, Date.now(), x, y, x, y);
                            el.dispatchEvent(new TouchEvent('touchstart', { bubbles: true,
                                cancelable: true, touches: [t], targetTouches: [t],
                                changedTouches: [t] }));
                            el.dispatchEvent(new TouchEvent('touchend', { bubbles: true,
                                cancelable: true, touches: [], targetTouches: [],
                                changedTouches: [t] }));
                        }
                    } catch (e) {}
                    try {
                        el.dispatchEvent(new PointerEvent('pointerdown', o));
                        el.dispatchEvent(new PointerEvent('pointerup', o));
                    } catch (e) {}
                    try {
                        el.dispatchEvent(new MouseEvent('mousedown', o));
                        el.dispatchEvent(new MouseEvent('mouseup', o));
                        el.dispatchEvent(new MouseEvent('click', o));
                    } catch (e) {}
                    if (typeof el.click === 'function') { try { el.click(); } catch (e) {} }
                };
                // The game's own order: the button whose class says play, then a guest entry,
                // then anything else visible — and if the login screen exposes a method, use it.
                const ranked = pressable.slice().sort(function (a, b) {
                    const score = function (el) {
                        const c = String(el.className || '').toLowerCase();
                        if (c.indexOf('btnplay') >= 0) return 0;
                        if (want === 'guest' && c.indexOf('guest') >= 0) return 1;
                        if (c.indexOf('connect') >= 0 || c.indexOf('login') >= 0) return 2;
                        if (c.indexOf('guest') >= 0) return 3;
                        return 4;
                    };
                    return score(a) - score(b);
                });
                if (want === 'guest') {
                    // Fresh profiles must use the client's full registration helper:
                    // _createGuest opens legalAgreement, and __dfRegisterGuest accepts
                    // it through the same close handler. Calling playWithGuest first
                    // only dereferences a null stored login; calling _createGuest alone
                    // leaves the agreement open forever and never requests a token.
                    if (!saved && typeof window.__dfRegisterGuest === 'function') {
                        try {
                            const reg = window.__dfRegisterGuest();
                            out.guest_registration = reg;
                            if (reg && reg.ok) pressed = 'window.__dfRegisterGuest()';
                        } catch (eReg) { emitErr = '__dfRegisterGuest: ' + eReg; }
                    }
                    const step = saved ? '_continueGuest' : '_createGuest';
                    const order = saved ? ['playWithGuest', step] : [step];
                    let oi = 0;
                    for (; oi < order.length && !pressed; oi++) {
                        const name = order[oi];
                        if (!ls || typeof ls[name] !== 'function') continue;
                        try {
                            ls[name]();
                            pressed = 'gui.loginScreen.' + name + '()';
                        } catch (e5) {
                            emitErr = 'loginScreen.' + name + ': ' + e5;
                        }
                    }
                    if (!pressed && saved && ls && typeof ls._continueGuestFollow === 'function') {
                        try { ls._continueGuestFollow(); pressed = 'gui.loginScreen._continueGuestFollow()'; }
                        catch (e5b) { emitErr = 'loginScreen._continueGuestFollow: ' + e5b; }
                    }
                    if (!pressed) {
                        pressed = emit(saved ? '_continueGuestBtn' : '_playGuestBtn');
                    }
                }
                if (!pressed) {
                    if (ranked.length) {
                        const pick = want === 'guest'
                            ? (ranked.filter(function (el) {
                                    return String(el.className || '').toLowerCase().indexOf('guest') >= 0;
                                })[0] || ranked[0])
                            : ranked[0];
                        fire(pick);
                        pressed = String(pick.className || '').slice(0, 70);
                    } else if (ls && lsMethod && lsMethod.length) {
                        try { ls[lsMethod[0]](); pressed = 'gui.loginScreen.' + lsMethod[0]; }
                        catch (e) { return _agentResult(false, out, 'loginScreen.'
                            + lsMethod[0] + ' threw: ' + e); }
                    }
                }
                out.pressed = pressed;
                out.emit_error = emitErr;
                // One call must show the transition it caused, or every step of a login flow
                // costs a round trip: re-read the screen right after pressing.
                try {
                    let after = _agentSnapshot();
                    const afterScreens = [];
                    const nodes2 = document.querySelectorAll('[class]');
                    for (let z = 0; z < nodes2.length && afterScreens.length < 8; z++) {
                        const n2 = nodes2[z], c2 = String(n2.className || '');
                        if (!/Form|Guest|server|Login|btnPlay|Popup|nickname/i.test(c2)) continue;
                        const r3 = n2.getBoundingClientRect ? n2.getBoundingClientRect() : null;
                        if (!r3 || !r3.width || !r3.height) continue;
                        afterScreens.push(c2.slice(0, 50) + '|'
                            + String(n2.textContent || '').trim().slice(0, 40));
                    }
                    out.after = { in_world: !!(after && after.in_world),
                                  connected: !!(after && after.connected),
                                  screens: afterScreens };
                } catch (e7) { out.after = 'ERR:' + e7; }
                if (!pressed) return _agentResult(false, out,
                    'nothing on the login screen could be pressed (no visible button and no '
                    + 'loginScreen method)');
                return _agentResult(true, out);
            },
            // Inbound chat ring (see `_agentHookChat`): last N retained
            // messages, oldest first. `limit` is capped at the ring's own
            // bound (200); `truncated` is true when older messages were
            // evicted from the ring or fall outside the returned window.
            'chat.recent': function(args) {
                try { _agentHookChat(window.gui && window.gui.chat); } catch (e) {}
                const ring = window.__agentChatRing || [];
                const limit = _agentCap(args && args.limit, 1, 200, 50);
                const messages = ring.slice(-limit);
                const dropped = window.__agentChatDropped || 0;
                return _agentResult(true, {
                    messages: messages,
                    truncated: dropped > 0 || ring.length > messages.length,
                    dropped: dropped,
                    retained: ring.length
                });
            },
            'chat.say': function(args) {
                const text = (args && args.text) || '';
                if (!text) return _agentResult(false, null, 'chat.say needs non-empty text');
                try {
                    if (window.gui && window.gui.chat && typeof window.gui.chat.sendMessage === 'function') {
                        window.gui.chat.sendMessage(text, 0);
                        return _agentResult(true, { via: 'gui.chat', channel: 'say' });
                    }
                    if (window.dofus && window.dofus.connectionManager) {
                        window.dofus.connectionManager.sendMessage('ChatClientMultiMessage',
                            { channel: 0, content: text, parameters: [] });
                        window.__agentMarkActivity('packet');
                        return _agentResult(true, { via: 'connectionManager', channel: 'say', verified: false });
                    }
                    return _agentResult(false, null, 'no chat transport available');
                } catch(err) { return _agentResult(false, null, err.toString()); }
            },
            'quest.advance': function(args) {
                // A dialog that is already open has to be answered, and answering is
                // the only way a talk objective ever completes: opening the NPC is
                // step one, choosing a reply is step two. Before this, `quest.advance`
                // could open a dialog and then had no way to finish it — which is why
                // 46% of the objectives in the KB (talk + deliver) could not move.
                //
                // The client exposes the whole dialog: gui.npcDialogUi._uiReplyHandler
                // (index) sends NpcDialogReplyMessage{replyId: replyIds[index]}.
                const pd0 = (window.gui && window.gui.playerData) || null;
                if (args && args.close && !(pd0 && pd0.isInDialog)) {
                    // Closing a dialog that is already gone is the state the caller
                    // asked for. Live 2026-10-29: the close that worked a beat after
                    // the page read it was answered `failed`, the controller retried
                    // it, and the retry fell through to the talk path and was refused
                    // for having no npc_id -- three steps lost per close.
                    return _agentResult(true,
                        { stage: 'dialog_closed', note: 'no dialog was open' }, null);
                }
                if (pd0 && pd0.isInDialog) {
                    // G33: the quest an NPC offers is a LINK in its own text (G32), and
                    // QuestStartRequestMessage is what this client sends when that link is
                    // clicked. This branch runs BEFORE the reply path because the reply
                    // path always sends something: with no `reply` it answered index 0,
                    // so a call that meant "accept the offered quest" was silently
                    // answering the NPC instead. The offer is the guard: only the id this
                    // dialog is offering right now can reach the wire, so a stale or
                    // invented id is refused (G31's rule) and the read half stays honest.
                    if (args && args.accept === true) {
                        const acceptState = _agentDialogState();
                        let offeredId = (acceptState && acceptState.start_quest != null)
                            ? Number(acceptState.start_quest) : null;
                        let acceptId = Number(args.quest_id || args.questId || 0) || null;
                        if (acceptId == null) {
                            return _agentResult(false,
                                { stage: 'accept_no_quest_id', offered: offeredId },
                                'accept needs the quest id the dialog is offering');
                        }
                        if (offeredId == null || offeredId !== acceptId) {
                            window.__agentLastTalk = { action_id: args && args.__action_id || null, at: Date.now(),
                                stage: 'quest_not_offered', quest_id: acceptId,
                                offered: offeredId };
                            return _agentResult(false,
                                { stage: 'quest_not_offered', quest_id: acceptId,
                                  offered: offeredId },
                                'this dialog is not offering quest ' + acceptId
                                + (offeredId == null ? ' (it offers none)'
                                                     : ' (it offers ' + offeredId + ')'));
                        }
                        // The same 5 s in-flight window the outside-dialog start uses:
                        // a second accept before the server answers is the 287-refusal
                        // loop's shape, and this request can be re-derived every step.
                        const acceptStarts = window.__agentQuestStarts
                            || (window.__agentQuestStarts = {});
                        const acceptPending = acceptStarts[acceptId] || null;
                        if (acceptPending
                                && Date.now() - Number(acceptPending.at || 0) < 5000) {
                            return _agentResult(true,
                                { stage: 'quest_start_pending', quest_id: acceptId,
                                  via: 'QuestStartRequestMessage', pending: true,
                                  accepted_offer: true }, null);
                        }
                        const acceptSend = _cmSend('QuestStartRequestMessage',
                            { questId: acceptId });
                        if (acceptSend.ok) acceptStarts[acceptId] = { at: Date.now() };
                        // Close the way a click on the client's own link does. Each
                        // path keeps its own try: one throwing must not lose the other
                        // (the close branch learned that with 148 null-deref failures).
                        const acceptUi = window.gui && window.gui.npcDialogUi;
                        const acceptHandler = window.gui && window.gui.npcDialogHandler;
                        if (acceptUi && typeof acceptUi.leaveDialog === 'function') {
                            try { acceptUi.leaveDialog(); } catch (acceptUiErr) {}
                        }
                        if (acceptHandler && typeof acceptHandler._closeDialog === 'function') {
                            try { acceptHandler._closeDialog(); } catch (acceptHErr) {}
                        }
                        let acceptClosed = false;
                        try {
                            const acceptAfter = _agentDialogState();
                            acceptClosed = !!(acceptAfter && acceptAfter.open === false);
                        } catch (acceptStateErr) {}
                        window.__agentLastTalk = { action_id: args && args.__action_id || null, at: Date.now(),
                            stage: acceptSend.ok ? 'quest_accept_sent' : 'quest_accept_failed',
                            quest_id: acceptId, via: 'QuestStartRequestMessage',
                            accepted_offer: true, closed: acceptClosed,
                            error: acceptSend.ok ? null : String(acceptSend.error || '') };
                        return _agentResult(acceptSend.ok,
                            { quest_id: acceptId, via: 'QuestStartRequestMessage',
                              accepted_offer: true, closed: acceptClosed },
                            acceptSend.ok ? null : acceptSend.error);
                    }
                    if (args && args.close) {
                        // Some NPC dialogs are one-way text with an empty reply
                        // list. There is no index to send; the client's own close
                        // path is the handler's LeaveDialogRequestMessage.
                        //
                        // It used to send that message with a `null` payload, and
                        // the live log called it: 148 failures read
                        // "dialog close failed: TypeError: Cannot read properties
                        // of null (reading 'id')". A guessed wire format is also
                        // the riskiest thing to do inside a dialog, since a
                        // malformed dialog packet is how a session gets ended.
                        // So: use the client's own two close paths, each in its
                        // own try (one throwing must not lose the other), and
                        // judge the result by whether the dialog actually
                        // closed - not by which call survived.
                        const beforeClose = _agentDialogState();
                        const attempts = [];
                        const closeUi = window.gui && window.gui.npcDialogUi;
                        const closeHandler = window.gui && window.gui.npcDialogHandler;
                        if (closeUi && typeof closeUi.leaveDialog === 'function') {
                            try { closeUi.leaveDialog(); attempts.push('npcDialogUi.leaveDialog:ok'); }
                            catch (uiErr) { attempts.push('npcDialogUi.leaveDialog:' + uiErr); }
                        }
                        if (closeHandler && typeof closeHandler._closeDialog === 'function') {
                            try { closeHandler._closeDialog(); attempts.push('npcDialogHandler._closeDialog:ok'); }
                            catch (hErr) { attempts.push('npcDialogHandler._closeDialog:' + hErr); }
                        }
                        const afterClose = _agentDialogState();
                        if (beforeClose && beforeClose.open === false) {
                            return _agentResult(true, { stage: 'dialog_closed', note: 'no dialog was open' },
                                null);
                        }
                        if (afterClose && afterClose.open === false) {
                            // Closed, whatever one of the paths threw on the way.
                            return _agentResult(true, { stage: 'dialog_closed', attempts: attempts }, null);
                        }
                        // The client closes on its own message, not inside leaveDialog:
                        // live 2026-10-29, both paths returned and the dialog was gone by
                        // the next observation. Calling that "still open" made a close
                        // that worked a failure, and the loop answered a dialog that was
                        // already leaving (8 rows, each retried once). The send is this
                        // call's action; the loop's settle waits for the dialog to go.
                        let sent = false;
                        for (let closeIdx = 0; closeIdx < attempts.length; closeIdx++) {
                            if (/:ok$/.test(attempts[closeIdx])) sent = true;
                        }
                        if (sent) {
                            return _agentResult(true, { stage: 'dialog_close_sent',
                                attempts: attempts, closed: false }, null);
                        }
                        return _agentResult(false, { attempts: attempts },
                            attempts.length
                                ? 'dialog still open after: ' + attempts.join(' | ').slice(0, 200)
                                : 'no dialog close path available');
                    }
                    // G33: a start-shaped call (a quest id and nothing else) meant
                    // "start this quest" outside a dialog and "answer reply 0" inside
                    // one, which is why 0 start-shaped rows in the corpus were ever sent
                    // inside a dialog -- the shape could not reach the start branch. For
                    // a quest this client has never accepted, refuse it: the honest form
                    // is accept=true, which the offer guard above checks. A known quest
                    // keeps the reply-0 behaviour the tutorial relies on.
                    const bareStartId = (args && (args.quest_id || args.questId)) || null;
                    if (bareStartId && args.reply === undefined
                            && args.reply_text == null
                            && args.npc_id == null && args.npcId == null
                            && args.objective_id == null && args.objectiveId == null
                            && !_agentQuestKnown(bareStartId)) {
                        const bareOffer = _agentDialogState();
                        window.__agentLastTalk = { action_id: args && args.__action_id || null, at: Date.now(),
                            stage: 'dialog_start_not_accept', quest_id: bareStartId,
                            offered: bareOffer ? bareOffer.start_quest : null };
                        return _agentResult(false,
                            { stage: 'dialog_start_not_accept', quest_id: bareStartId,
                              offered: bareOffer ? bareOffer.start_quest : null },
                            'a dialog is open: pass accept=true for the quest it offers, '
                            + 'or reply/reply_text/close');
                    }
                    let want = (args && args.reply !== undefined) ? parseInt(args.reply, 10) : 0;
                    if (isNaN(want)) want = 0;
                    // A reply can be named by the text the policy saw instead of
                    // by an index. Indices are positional and change with the
                    // server's ordering; the text is what the policy reasons
                    // about. Exact normalized match only -- a fuzzy match could
                    // silently pick "Non, merci" for "Oui". A page that moved on
                    // and offers a single reply is the one exception; the helper
                    // reports the substitution.
                    let textFallback = null;
                    if (args && args.reply_text != null) {
                        const resolved = _agentReplyIndexForText(args.reply_text);
                        const plan = _agentReplyPlan(args, resolved);
                        if (plan.error) {
                            return _agentResult(false, plan.data, plan.error);
                        }
                        textFallback = plan.fallback;
                        want = plan.want;
                    }
                    // Which object owns the reply sender differs by build. On 1.74
                    // `gui.npcDialogHandler` receives NpcDialogCreationMessage and
                    // holds both `replyIds` and `_uiReplyHandler`, while
                    // `gui.npcDialogUi` is only the view. Requiring the view made
                    // every open dialog fail with "npcDialogUi is unavailable"
                    // while the handler sat right beside it. Accept either, and
                    // refuse only when neither can send.
                    const dialogOwners = [];
                    const addOwner = function(label, owner) {
                        if (!owner) return;
                        if (typeof owner._uiReplyHandler === 'function') {
                            dialogOwners.push({ owner: owner, fn: owner._uiReplyHandler,
                                                label: label + '._uiReplyHandler',
                                                ids: owner.replyIds || null });
                        }
                        if (typeof owner.replyHandler === 'function') {
                            dialogOwners.push({ owner: owner, fn: owner.replyHandler,
                                                label: label + '.replyHandler',
                                                ids: owner.replyIds || null });
                        } else if (owner.replyHandler && typeof owner.replyHandler === 'object'
                                   && typeof owner.replyHandler._uiReplyHandler === 'function') {
                            dialogOwners.push({ owner: owner.replyHandler,
                                                fn: owner.replyHandler._uiReplyHandler,
                                                label: label + '.replyHandler._uiReplyHandler',
                                                ids: owner.replyHandler.replyIds || owner.replyIds || null });
                        }
                    };
                    try { addOwner('gui.npcDialogHandler', window.gui.npcDialogHandler); } catch (e) {}
                    try { addOwner('gui.npcDialogUi', window.gui.npcDialogUi); } catch (e) {}
                    if (!dialogOwners.length) {
                        return _agentResult(false, { dialog_owners: [] },
                            'in a dialog but no reply handler is available (npcDialogHandler/npcDialogUi missing)');
                    }
                    // The ids and the sender can live on different objects: the
                    // handler received the reply list, the view forwards clicks.
                    // Use the first populated list with the first sender.
                    let pick = dialogOwners[0];
                    for (let dpi = 0; dpi < dialogOwners.length; dpi++) {
                        if (dialogOwners[dpi].ids && dialogOwners[dpi].ids.length) {
                            pick = dialogOwners[dpi];
                            break;
                        }
                    }
                    let ids = pick.ids || null;
                    if (!ids) {
                        for (let dpi2 = 0; dpi2 < dialogOwners.length; dpi2++) {
                            if (dialogOwners[dpi2].ids) { ids = dialogOwners[dpi2].ids; break; }
                        }
                    }
                    // A dialog is open, but the replies have not arrived yet.
                    //
                    // `isInDialog` flips when the dialog opens; the reply list is filled
                    // by the message that carries it, a moment later. Replying in that gap
                    // sent reply index 0 into a list that did not exist — which either
                    // closes the dialog or picks the wrong answer, and in both cases the
                    // objective does not advance and nothing says why. Wait instead: the
                    // loop calls again in a second, and by then the list is there.
                    if (!ids) {
                        window.__agentLastTalk = { action_id: args && args.__action_id || null,
                            at: Date.now(), stage: 'dialog_open_no_replies',
                            replies: null, want: want
                        };
                        return _agentResult(false, { stage: 'dialog_open_no_replies' },
                            'a dialog is open but replyIds is not populated yet; retry in a moment');
                    }
                    if (!ids.length) {
                        window.__agentLastTalk = { action_id: args && args.__action_id || null,
                            at: Date.now(), stage: 'dialog_open_no_choices',
                            replies: 0, want: want
                        };
                        return _agentResult(false, { stage: 'dialog_open_no_choices', replies: 0 },
                            'the dialog offers no replies; it may need to be closed instead');
                    }
                    if (want >= ids.length) {
                        return _agentResult(false, { replies: ids.length },
                            'dialog has ' + ids.length + ' replies; asked for index ' + want);
                    }
                    try {
                        const talkUi = (window.gui && window.gui.npcDialogUi) || null;
                        const talkTexts = (talkUi && talkUi.replies) || [];
                        const talkQuestion = (talkUi && talkUi.currentMsg != null)
                            ? _agentPlainText(talkUi.currentMsg) : null;
                        const talkReply = talkTexts[want] != null
                            ? _agentPlainText(talkTexts[want]) : null;
                        const talkReplyId = ids[want] != null ? ids[want] : null;
                        pick.fn.call(pick.owner, want);
                        // Question + chosen reply + server id is the free label
                        // for the dialog policy: an outcome later says whether
                        // this choice advanced the objective.
                        window.__agentLastTalk = { action_id: args && args.__action_id || null,
                            at: Date.now(), stage: 'replied', replied: want,
                            replies: ids.length, reply_ids: ids.slice(0, 8),
                            reply_id: talkReplyId, reply_text: talkReply,
                            question: talkQuestion, via: pick.label,
                            text_fallback: textFallback
                        };
                        return _agentResult(true, { replied: want, replies: ids.length,
                            reply_id: talkReplyId, reply_text: talkReply,
                            via: pick.label, text_fallback: textFallback });
                    } catch (e) {
                        window.__agentLastTalk = { action_id: args && args.__action_id || null,
                            at: Date.now(), stage: 'reply_threw', error: String(e)
                        };
                        return _agentResult(false, null, 'reply failed: ' + e);
                    }
                }

                // Two ways to advance, both captured on 2026-10-22:
                //   explicit objective -> QuestObjectiveValidationMessage
                //   otherwise          -> talk to the NPC (npcActionId 3) and let
                //                         the dialog drive the step.
                const questId = (args && (args.quest_id || args.questId)) || null;
                const objectiveId = (args && (args.objective_id || args.objectiveId)) || null;
                if (questId && objectiveId) {
                    const qid = Number(questId), oid = Number(objectiveId);
                    const claim = _questClaimCheck(qid, oid);
                    // Every attempt is a candidate training row: the reason is the
                    // precondition the gate believes it is enforcing. The trajectory
                    // captures console lines, so this is the feature that lets the
                    // label extractor see refusals and not only packets.
                    try {
                        console.log('[AgentGuard] claim ' + (claim.ok ? 'allowed' : 'refused')
                            + ' quest=' + qid + ' objective=' + oid
                            + (claim.ok ? '' : ' reason=' + claim.reason));
                    } catch (e) {}
                    if (!claim.ok) {
                        window.__agentLastTalk = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'validate_refused',
                            quest_id: qid, objective_id: oid, reason: claim.reason };
                        return _agentResult(false, claim, claim.error);
                    }
                    window.__agentLastValidate = { quest_id: qid, objective_id: oid,
                                                   at: Date.now() };
                    const r = _cmSend('QuestObjectiveValidationMessage',
                        { questId: qid, objectiveId: oid });
                    return _agentResult(r.ok, { quest_id: qid, objective_id: oid },
                        r.ok ? null : r.error);
                }
                // Accepting a quest is not talking to an NPC. The client's own quest
                // link and quest book send QuestStartRequestMessage. This handler used
                // to fall through to "talk to the first NPC on the map", so a call
                // that meant "start quest 584" produced the same "no NPC on this map"
                // failure 70 times in one recorded session. When the client already
                // knows the quest (active or finished), keep the talk path below.
                const sq0 = window.gui && window.gui.playerData
                    && window.gui.playerData.quests
                    && window.gui.playerData.quests.standardQuests;
                if (questId && sq0) {
                    let known = false;
                    try {
                        known = (typeof sq0.isActiveQuestById === 'function'
                                    && sq0.isActiveQuestById(questId))
                             || (typeof sq0.isFinishedQuestById === 'function'
                                    && sq0.isFinishedQuestById(questId));
                    } catch (e) {}
                    if (!known) {
                        // The client reports the request as sent; the server decides
                        // whether to activate the quest, and QuestStartedMessage is
                        // what moves it into standardQuests. A quest whose
                        // prerequisites are unmet never does, and reporting ok every
                        // step made quest 584 an endless no-op. Check the previous
                        // request before sending another.
                        const starts = window.__agentQuestStarts
                            || (window.__agentQuestStarts = {});
                        const startKey = Number(questId);
                        const pendingStart = starts[startKey] || null;
                        const nowStart = Date.now();
                        if (pendingStart) {
                            const waited = nowStart - Number(pendingStart.at || 0);
                            if (waited < 5000) {
                                window.__agentLastTalk = { action_id: args && args.__action_id || null,
                                    at: nowStart, stage: 'quest_start_pending',
                                    quest_id: startKey, waited_ms: waited
                                };
                                // Still in flight, not a failed directive: the
                                // autopilot abandons a goal after three ok=false
                                // steps, and a slow acknowledgement is not one.
                                // The planner counts the attempt from the
                                // observation, which still says "not active".
                                return _agentResult(true,
                                    { quest_id: startKey, via: 'QuestStartRequestMessage',
                                      pending: true, waited_ms: waited,
                                      unverified: true }, null);
                            }
                            delete starts[startKey];
                            window.__agentLastTalk = { action_id: args && args.__action_id || null,
                                at: nowStart, stage: 'quest_not_activated',
                                quest_id: startKey, waited_ms: waited
                            };
                            return _agentResult(false,
                                { quest_id: startKey, via: 'QuestStartRequestMessage',
                                  not_activated: true, waited_ms: waited },
                                'the server did not activate quest ' + startKey
                                + ' after the start request');
                        }
                        const start = _cmSend('QuestStartRequestMessage',
                            { questId: Number(questId) });
                        if (start.ok) starts[startKey] = { at: Date.now() };
                        window.__agentLastTalk = { action_id: args && args.__action_id || null,
                            at: Date.now(),
                            stage: start.ok ? 'quest_start_sent' : 'quest_start_failed',
                            quest_id: startKey,
                            error: start.ok ? null : String(start.error || '')
                        };
                        // ok here means the client sent the request, not that the
                        // server accepted it (measured live with an invented id,
                        // which returned ok with nothing activated): activation is
                        // confirmed only by the quest entering standardQuests.
                        return _agentResult(start.ok,
                            { quest_id: startKey, via: 'QuestStartRequestMessage',
                              unverified: true },
                            start.ok ? null : start.error);
                    }
                }
                // The objective names its NPC; the planner passes it as npc_id. This
                // handler used to ignore that and talk to the FIRST NPC on the map,
                // which is a different person — the call succeeded, nothing advanced,
                // and the loop spent its budget re-sending it. Talking to the wrong
                // NPC and reporting ok is worse than failing: it hides the mistake.
                // Without an npc_id the only honest answer is the list of NPCs here,
                // so the caller can choose one instead of guessing.
                let wantNpc = Number((args && (args.npc_id || args.npcId)) || 0) || null;
                if (!wantNpc) {
                    const hereActors = _listNpcActors().slice(0, 20);
                    // If an NPC on this map has an active quest indicator for this quest or has question/exclamation:
                    let questTarget = null;
                    if (questId) {
                        for (let iq = 0; iq < hereActors.length; iq++) {
                            const ha = hereActors[iq];
                            if ((ha.quests_to_valid && ha.quests_to_valid.indexOf(questId) >= 0) ||
                                (ha.quests_to_start && ha.quests_to_start.indexOf(questId) >= 0)) {
                                questTarget = ha;
                                break;
                            }
                        }
                    }
                    if (!questTarget) {
                        for (let iq2 = 0; iq2 < hereActors.length; iq2++) {
                            if (hereActors[iq2].has_question || hereActors[iq2].has_exclamation) {
                                questTarget = hereActors[iq2];
                                break;
                            }
                        }
                    }
                    if (questTarget) {
                        wantNpc = questTarget.templateId;
                    }
                }
                if (!wantNpc) {
                    const hereNpcs = _listNpcActors().slice(0, 20).map(function (n) {
                        return { npc_id: n.templateId, actor_id: n.contextualId, cell: n.cell };
                    });
                    window.__agentLastTalk = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'npc_id_required',
                        quest_id: questId, npcs_here: hereNpcs.length };
                    return _agentResult(false,
                        { quest_id: questId, npcs_here: hereNpcs, reason: 'npc_id_required' },
                        'quest is active but no npc_id was given; npcs on this map: '
                        + (hereNpcs.length
                            ? hereNpcs.map(function (n) { return n.npc_id; }).join(',')
                            : 'none'));
                }
                const found = _findNpcActor(wantNpc);
                const npc = found.actor;
                const npcIds = found.seen;
                if (wantNpc && !npc) {
                    // The right answer here is "you are on the wrong map", because that
                    // is what the agent can act on. The old code either talked to
                    // somebody else or reported a bare "no NPC".
                    const here = _currentMapId();
                    window.__agentLastTalk = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'npc_not_on_map',
                        wanted_npc: wantNpc, map_id: here, npcs_here: npcIds };
                    return _agentResult(false, { quest_id: questId, wanted_npc: wantNpc,
                        map_id: here, npcs_here: npcIds },
                        'npc ' + wantNpc + ' is not on map ' + here + ' (npcs here: '
                        + (npcIds.length ? npcIds.join(',') : 'none') + ')');
                }
                if (!npc) {
                    return _agentResult(false, { quest_id: questId },
                        'no NPC on this map to talk to; pass objective_id to validate directly');
                }
                // Negative ids are this build's normal NPC actor ids, not a
                // sentinel: measured live 2026-10-28 20:22 on map 145490944, NPC
                // 3900 ("Roki") is actorId -4, and the client's own contextual
                // menu sends exactly that value as `npcId`. The old refusal for
                // any id < 0 therefore made every NPC talk impossible. The id
                // that must never be named is the one with no actor behind it,
                // so resolve the live actor and require a finite id.
                const resolvedId = npc.contextualId != null
                    ? Number(npc.contextualId) : NaN;
                let liveActor = null;
                try {
                    const amResolve = window.actorManager
                        || (window.isoEngine && window.isoEngine.actorManager);
                    if (amResolve && typeof amResolve.getActor === 'function'
                            && isFinite(resolvedId)) {
                        liveActor = amResolve.getActor(resolvedId) || null;
                    }
                } catch (e) {}
                if (!isFinite(resolvedId) && !liveActor) {
                    return _agentResult(false, {
                        quest_id: questId, npc_template: npc.templateId,
                        npc_cell: npc.cell, npc_contextual_id: npc.contextualId },
                        'npc ' + npc.templateId + ' has no actor id and no live actor '
                            + 'in the client model (got ' + npc.contextualId + '), so a '
                            + 'talk request cannot name it');
                }
                if (isFinite(resolvedId)) npc.contextualId = resolvedId;
                const mapId = _currentMapId();
                // The wire field is the actor's contextual id, which this build
                // stores as `actorId` (the menu sends `npcId: actorId`). The template
                // id talks to nobody.
                const doTalk = function () {
                    // The client's own tap path. `openNpcContextualMenu()` fires the
                    // scenario's NPC_INTERACTION condition (the tutorial's claim) and
                    // prepares the dialog handler before sending the action; the raw
                    // packet skips both and the server refused every tutorial talk
                    // (NpcGenericActionFailureMessage, measured 2026-10-28), while the
                    // same click through this path opened the dialog and completed the
                    // objective.
                    try {
                        const am3 = window.actorManager
                            || (window.isoEngine && window.isoEngine.actorManager);
                        const live = am3 && typeof am3.getActor === 'function'
                            ? am3.getActor(Number(npc.contextualId)) : null;
                        if (live && typeof live.openNpcContextualMenu === 'function') {
                            live.openNpcContextualMenu();
                            return { ok: true, via: 'actor.openNpcContextualMenu' };
                        }
                    } catch (e) {}
                    return _cmSend('NpcGenericActionRequestMessage',
                        { npcId: npc.contextualId, npcActionId: 3, npcMapId: mapId });
                };
                // Talking from the far side of the map does nothing in this game, and
                // the planner has no cell to walk to — only the client knows where the
                // NPC stands. So walk first, then talk, the same way the client does
                // before attacking a monster group.
                let ua = null;
                try {
                    const am2 = window.actorManager
                        || (window.isoEngine && window.isoEngine.actorManager);
                    ua = am2 && am2.userActor;
                } catch (e) {}
                const myCell = ua && ua.cellId != null ? Number(ua.cellId) : null;
                const npcCell = npc.cell != null ? Number(npc.cell) : null;
                const talkData = { quest_id: questId, npc_template: npc.templateId,
                    npc_contextual_id: npc.contextualId, map_id: mapId,
                    npc_cell: npcCell, my_cell: myCell };

                // Already next to the NPC: the talk request is valid immediately.
                if (myCell != null && npcCell != null && _cellsAdjacent(myCell, npcCell)) {
                    const talkNow = doTalk();
                    window.__agentLastTalk = { action_id: args && args.__action_id || null, at: Date.now(),
                        stage: talkNow.ok ? 'talked' : 'talk_failed',
                        npc_template: npc.templateId, npc_contextual_id: npc.contextualId,
                        map_id: mapId, npc_cell: npcCell, my_cell: myCell,
                        error: talkNow.ok ? null : String(talkNow.error || '') };
                    talkData.via = 'talked';
                    return _agentResult(talkNow.ok, talkData, talkNow.ok ? null : talkNow.error);
                }

                // The NPC stands on its own cell, and the server does not accept a
                // move onto it. `_movePlayerOnMap(cell, true, cb)` is the client's own
                // "walk next to this cell, then call me" form — the same one it uses
                // before harvesting or opening a door. Passing false (the old call)
                // aimed the path at the occupied cell, which never arrived.
                const iso2 = window.isoEngine;
                if (myCell != null && npcCell != null && iso2
                        && typeof iso2._movePlayerOnMap === 'function') {
                    let walkError = null;
                    let movedState = 'unavailable';
                    try {
                        movedState = _agentWalkCell(npcCell, true, function (err) {
                            if (err) {
                                walkError = String(err && err.message || err);
                                window.__agentLastTalk = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'walk_failed',
                                    npc_template: npc.templateId,
                                    npc_contextual_id: npc.contextualId, map_id: mapId,
                                    npc_cell: npcCell, my_cell: myCell, error: walkError };
                                return;
                            }
                            try { doTalk(); } catch (e) {}
                        });
                    } catch (e) { walkError = String(e); }
                    if ((movedState === 'issued' || movedState === 'deferred') && !walkError) {
                        window.__agentLastTalk = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'walking_then_talking',
                            npc_template: npc.templateId,
                            npc_contextual_id: npc.contextualId, map_id: mapId,
                            npc_cell: npcCell, my_cell: myCell };
                        talkData.via = 'walking to npc then talking';
                        return _agentResult(true, talkData);
                    }
                    // The client's adjacency form refused -- `noPath:<me>:<npc>` on a
                    // map where the NPC is two cells away, twelve times in one live run.
                    // Do the same job with the form that is verified to work: walk to a
                    // free cell beside the NPC, nearest first, and talk from there.
                    const beside = _agentWalkBeside(npcCell, doTalk);
                    if (beside != null) {
                        window.__agentLastTalk = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'walking_beside',
                            npc_template: npc.templateId,
                            npc_contextual_id: npc.contextualId, map_id: mapId,
                            npc_cell: npcCell, my_cell: myCell, beside_cell: beside,
                            client_error: walkError };
                        talkData.via = 'walking beside npc then talking';
                        talkData.beside_cell = beside;
                        return _agentResult(true, talkData);
                    }
                    // Nothing beside it would take a walk either. Say which cells were
                    // free and which were tried, so the caller learns a fact about this
                    // spot instead of the word "noPath".
                    const besideReport = window.__agentWalkBeside || {};
                    window.__agentLastTalk = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'walk_failed',
                        npc_template: npc.templateId, npc_contextual_id: npc.contextualId,
                        map_id: mapId, npc_cell: npcCell, my_cell: myCell,
                        error: walkError, free_beside: besideReport.candidates || [],
                        tried_beside: besideReport.tried || [] };
                    return _agentResult(false, talkData,
                        'could not walk next to npc ' + npc.templateId + ': '
                        + (walkError || 'the client returned no path')
                        + '; free cells beside it: '
                        + ((besideReport.candidates || []).join('/') || 'none')
                        + (besideReport.tried && besideReport.tried.length
                            ? ' (refused: ' + besideReport.tried.join('/') + ')' : ''));
                }
                // No movement API or no path: report the honest failure instead of
                // sending a talk the server will ignore from this distance.
                window.__agentLastTalk = { action_id: args && args.__action_id || null, at: Date.now(), stage: 'not_adjacent',
                    npc_template: npc.templateId, npc_contextual_id: npc.contextualId,
                    map_id: mapId, npc_cell: npcCell, my_cell: myCell };
                return _agentResult(false, talkData,
                    'npc ' + npc.templateId + ' is at cell ' + npcCell
                        + ' and the character is at cell ' + myCell
                        + '; the client could not walk next to it');
            },
            'inv.sell': function(args) {
                // Same wire call as hdv.list; resolved through the map, not `this`,
                // because handlers are invoked as bare functions.
                return _agentHandlers['hdv.list'](args);
            },
            'hdv.scan': function(args) {
                // ExchangeBidHouseTypeMessage opens a category, then
                // ExchangeBidHouseListMessage lists it. Both need an open
                // exchange: the server ignores them otherwise, which is why this
                // reports the missing precondition instead of pretending.
                //
                // Prices arrive asynchronously (ExchangeBidHouseInListAddedMessage,
                // ObjectAveragePricesMessage) and are cached by __PriceCache. If
                // the cache already has a number for this item, return it --
                // asking the server again would just cost a round trip.
                let type = (args && (args.type || args.category)) || null;
                let id = (args && (args.id || args.item_type)) || null;
                const itemName = (args && args.item) || null;
                let gid = args && args.gid != null ? Number(args.gid) : null;

                if (gid == null && itemName) {
                    const found = _findItem(itemName);
                    if (found.length && found[0].gid != null) gid = Number(found[0].gid);
                }

                if (gid != null) {
                    const stats = __PriceCache.stats(gid) || __PriceCache.averageOf(gid);
                    if (stats) {
                        return _agentResult(true, { gid: gid, item: itemName, stats: stats,
                            note: 'cached from a server message; age_ms says how fresh' });
                    }
                }

                if (type == null && id == null) {
                    // No category given but we know the item: ask for the whole
                    // average table, which is one message and covers every item.
                    if (gid != null || itemName) {
                        const ra = _cmSend('ObjectAveragePricesGetMessage', {});
                        if (!ra.ok) return _agentResult(false, { item: itemName }, ra.error);
                        return _agentResult(true, { gid: gid, item: itemName,
                            sent: [{ message: 'ObjectAveragePricesGetMessage' }],
                            note: 'average table requested; call hdv.scan again once it arrives' });
                    }
                    return _agentResult(false, null, 'hdv.scan needs an item, a category type or an item type id');
                }

                const sent = [];
                if (type != null) {
                    const r1 = _cmSend('ExchangeBidHouseTypeMessage', { type: Number(type) });
                    if (!r1.ok) return _agentResult(false, null, r1.error);
                    sent.push({ message: 'ExchangeBidHouseTypeMessage', type: Number(type) });
                }
                if (id != null) {
                    const r2 = _cmSend('ExchangeBidHouseListMessage', { id: Number(id) });
                    if (!r2.ok) return _agentResult(false, null, r2.error);
                    sent.push({ message: 'ExchangeBidHouseListMessage', id: Number(id) });
                }
                return _agentResult(true, { gid: gid, item: itemName, sent: sent,
                    note: 'category opened; prices arrive as ExchangeBidHouseInListAddedMessage and are cached for the next hdv.scan' });
            },
            'hdv.list': function(args) {
                const itemName = (args && args.item) || null;
                let price = args && (args.price != null ? Number(args.price) : null);
                let qty = args && (args.quantity != null ? Number(args.quantity) : 1);
                if (!itemName) return _agentResult(false, null, 'hdv.list needs an item name');

                const matches = _findItem(itemName);
                if (!matches.length) return _agentResult(false, { item: itemName }, 'item not in inventory');
                if (matches.length > 1 && !matches[0].uid) {
                    return _agentResult(false, { item: itemName, matches: matches.length }, 'ambiguous item name');
                }
                const entry = matches[0];
                const uid = entry.uid;

                // Price resolution. An explicit price always wins. Otherwise use a
                // number the SERVER sent (cached by __PriceCache) and say so in
                // `price_source`; never invent one. A listing at a made-up price is
                // money lost quietly, which is the one failure nobody notices.
                let priceSource = 'explicit';
                let rule = (args && args.price_rule) || 'median_minus_1';
                if (price == null || !isFinite(price) || price <= 0) {
                    if (rule === 'fixed') {
                        // `fixed` means the caller knows the number. If it did not
                        // supply one there is nothing to resolve, so refuse.
                        return _agentResult(false, { item: itemName },
                            'hdv.list price_rule=fixed needs an explicit price');
                    }
                    const st = entry.gid != null
                        ? (__PriceCache.stats(entry.gid) || __PriceCache.averageOf(entry.gid))
                        : null;
                    if (!st) {
                        return _agentResult(false, { item: itemName, gid: entry.gid },
                            'hdv.list needs a price: none was given and no measured market price is cached for this item (run hdv.scan first)');
                    }
                    const basis = st.median || st.average;
                    price = Math.max(1, basis - 1);
                    priceSource = rule + ':' + st.source;
                }

                const have = entry.quantity != null ? Number(entry.quantity) : null;
                if (have != null && have > 0 && qty > have) qty = have;

                const r = _cmSend('ExchangeObjectMovePricedMessage',
                    { objectUID: uid, quantity: qty, price: price });
                return _agentResult(r.ok, { item: entry.name, object_uid: uid, quantity: qty,
                    price: price, price_source: priceSource,
                    note: 'listing_open: the sale depends on a buyer, not on us' },
                    r.ok ? null : r.error);
            },
            'hdv.buy': function(args) {
                args = args || {};
                let qty = _agentNum(args.quantity != null ? args.quantity : args.qty);
                if (qty == null || qty < 1) qty = 1;
                let maxPrice = _agentNum(args.max_price);
                let explicitPrice = _agentNum(args.price);
                let uid = _agentNum(args.uid != null ? args.uid : args.listing_uid);
                let gid = _agentNum(args.gid);
                const itemName = args.item || null;

                if (gid == null && itemName) {
                    const found = _findItem(itemName);
                    if (found.length && found[0].gid != null) gid = Number(found[0].gid);
                }
                let price = explicitPrice;
                let priceSource = explicitPrice != null ? 'explicit' : 'cache';
                if (uid == null) {
                    if (gid == null) {
                        return _agentResult(false,
                            { item: itemName, reason: 'listing_uid_or_gid_required' },
                            'hdv.buy needs a listing uid, or a gid/item with a cached server price');
                    }
                    const rows = (__PriceCache.listings && __PriceCache.listings[gid]) || [];
                    let best = null;
                    for (let i = 0; i < rows.length; i++) {
                        let row = rows[i];
                        if (row == null || row.uid == null || !(Number(row.price) > 0)) continue;
                        if (maxPrice != null && Number(row.price) > maxPrice) continue;
                        if (best == null || Number(row.price) < Number(best.price)) best = row;
                    }
                    if (best == null) {
                        return _agentResult(false,
                            { gid: gid, item: itemName, cached: rows.length, max_price: maxPrice },
                            'hdv.buy found no cached listing at or below max_price; run hdv.scan on this item first');
                    }
                    uid = Number(best.uid);
                    price = Number(best.price);
                    priceSource = 'cache';
                }
                if (price == null || !(price > 0)) {
                    return _agentResult(false, { uid: uid, gid: gid },
                        'hdv.buy needs the listing price; pass price or use a cached listing');
                }
                if (maxPrice != null && price > maxPrice) {
                    return _agentResult(false, { uid: uid, price: price, max_price: maxPrice },
                        'hdv.buy refused: listing price is above max_price');
                }
                if (maxPrice == null && explicitPrice == null) {
                    return _agentResult(false, { uid: uid, price: price },
                        'hdv.buy needs max_price (or an explicit price) so the purchase is bounded');
                }
                const r = _cmSend('ExchangeBidHouseBuyMessage', { uid: uid, qty: qty, price: price });
                return _agentResult(r.ok, {
                    listing_uid: uid, gid: gid, item: itemName, quantity: qty,
                    price: price, total: price * qty, price_source: priceSource
                }, r.ok ? null : r.error);
            },
            'inv.equip': function(args) {
                args = args || {};
                let bag = null;
                try {
                    const pd = window.gui && window.gui.playerData;
                    bag = pd && pd.inventory ? pd.inventory : null;
                    if (bag && bag.presets == null
                            && typeof bag.getCorrectInventory === 'function') {
                        bag = bag.getCorrectInventory(bag._type) || bag;
                    }
                } catch (e) {}
                let presets = (bag && bag.presets) || null;
                const rows = [];
                try {
                    if (presets && typeof presets === 'object') {
                        const keys = Array.isArray(presets) ? [] : Object.keys(presets);
                        const limit = Array.isArray(presets) ? presets.length : keys.length;
                        for (let i = 0; i < limit && rows.length < 24; i++) {
                            const key = Array.isArray(presets) ? null : keys[i];
                            let preset = Array.isArray(presets) ? presets[i] : presets[key];
                            if (preset == null) continue;
                            rows.push({
                                preset_id: key != null ? Number(key)
                                    : (preset.presetId != null ? Number(preset.presetId) : null),
                                name: typeof preset.name === 'string' ? preset.name.slice(0, 40) : null
                            });
                        }
                    }
                } catch (e2) {}
                let wanted = _agentNum(args.preset_id != null ? args.preset_id : args.preset);
                const wantedName = typeof args.name === 'string' ? args.name.toLowerCase() : null;
                const directUid = _agentNum(args.object_uid);
                if (directUid != null) {
                    // The client's own context-menu path: getCorrectInventoryByItemInstance
                    // (item).equipItem(objectUID). Measured in the served bundle, so this
                    // sends the game's own equip request instead of a guessed packet.
                    const manager = window.gui && window.gui.playerData
                        && window.gui.playerData.inventoryManager;
                    const base = window.gui && window.gui.playerData
                        && window.gui.playerData.inventory;
                    let instance = null;
                    try {
                        let objs = base && (base.objects || base.items);
                        if (Array.isArray(objs)) {
                            for (let oi = 0; oi < objs.length; oi++) {
                                if (objs[oi] && Number(objs[oi].objectUID) === directUid) {
                                    instance = objs[oi]; break;
                                }
                            }
                        } else if (objs && typeof objs === 'object') {
                            instance = objs[directUid] || null;
                            if (!instance) {
                                for (const ok2 in objs) {
                                    if (objs[ok2] && Number(objs[ok2].objectUID) === directUid) {
                                        instance = objs[ok2]; break;
                                    }
                                }
                            }
                        }
                    } catch (e6) {}
                    if (!instance || !manager
                            || typeof manager.getCorrectInventoryByItemInstance !== 'function') {
                        return _agentResult(false, { object_uid: directUid },
                            'object_uid_not_found or direct equip unavailable');
                    }
                    const bag2 = manager.getCorrectInventoryByItemInstance(instance);
                    if (!bag2 || typeof bag2.equipItem !== 'function') {
                        return _agentResult(false, { object_uid: directUid },
                            'inventory does not expose equipItem');
                    }
                    // equipItem is silent on four different gates: the object is not in
                    // *this* bag, its position is not `notEquipped` (63), the template is
                    // missing (`i.item` undefined), or the type category is not
                    // equippable. A plain `ok` cannot tell them apart, so every gate the
                    // call can hit is reported and "sent no message" is a failure.
                    const template = instance.item || null;
                    const ttype = template && template.type ? template.type : null;
                    // doDefaultAction (double-tap) branches on `usable` before it ever
                    // reaches isEquippable; the tutorial hammer is a quest type with no
                    // possiblePositions, so its only client path is ObjectUseMessage.
                    let usable = false;
                    try {
                        usable = template && typeof template.getProperty === 'function'
                            ? !!template.getProperty('usable') : !!(template && template.usable);
                    } catch (e6a) {}
                    let bagObj = null;
                    try {
                        const bObjs = bag2.objects || null;
                        bagObj = bObjs ? (Array.isArray(bObjs) ? null : bObjs[directUid]) : null;
                        if (!bagObj && bObjs && Array.isArray(bObjs)) {
                            for (let bi = 0; bi < bObjs.length; bi++) {
                                if (bObjs[bi] && Number(bObjs[bi].objectUID) === directUid) {
                                    bagObj = bObjs[bi]; break;
                                }
                            }
                        }
                    } catch (e6b) {}
                    let equippedBefore = [];
                    try { equippedBefore = bag2.equippedItems ? Object.keys(bag2.equippedItems) : []; } catch (e6c) {}
                    const sent = [];
                    const emittedArgs = [];
                    let dmsg = window.dofus && window.dofus.sendMessage;
                    if (typeof dmsg === 'function') {
                        window.dofus.sendMessage = function (name) {
                            sent.push(String(name));
                            // The arguments matter as much as the name: a position of 63 is the
                            // "not equipped" marker, so a message carrying it cannot have worn
                            // anything. Live 2026-11-07: equipItem emitted exactly that and the
                            // handler called it a success.
                            emittedArgs.push(arguments[1] || null);
                            return dmsg.apply(window.dofus, arguments);
                        };
                    }
                    let er = null, thrown = null;
                    try { er = bag2.equipItem(directUid); }
                    catch (e7) { thrown = String((e7 && e7.message) || e7); }
                    finally {
                        if (typeof dmsg === 'function') window.dofus.sendMessage = dmsg;
                    }
                    // Did it actually move? `sent` only says a message left, and equipItem is
                    // silent about which of its four gates refused. Measured live 2026-11-07:
                    // Roki's Cap (typeId 16, possiblePositions [6]) came back with
                    // messages:["ObjectSetPositionMessage"], slot:null and equipped_after
                    // unchanged -- reported ok while nothing was worn, and the loop moved on.
                    let wornNow = false;
                    try {
                        const eqNow = bag2.equippedItems || {};
                        for (const wk in eqNow) {
                            if (!Object.prototype.hasOwnProperty.call(eqNow, wk)) continue;
                            if (eqNow[wk] && Number(eqNow[wk].objectUID) === directUid) {
                                wornNow = true; break;
                            }
                        }
                    } catch (e6e) {}
                    // A remove is the other direction: success there is the item becoming
                    // *unworn*, so "worn now" says nothing about whether the send worked. Only
                    // an equip may be retried on the strength of `wornNow`.
                    const isRemoveEarly = (args.remove === true || args.unequip === true
                                         || _agentNum(args.slot) === -1);
                    let pointless = false;
                    for (let pe = 0; pe < emittedArgs.length; pe++) {
                        const pa = emittedArgs[pe];
                        // Exactly 63, not "missing": a message with no position is unknown, and
                        // the older rule (one send per click) still applies to it.
                        if (pa && Number(pa.position) === 63) {
                            pointless = true; break;
                        }
                    }
                    let equipItemEmitted = null;
                    if (!isRemoveEarly && !wornNow && !thrown && sent.length && pointless) {
                        // Clear the guard so the chain below can try the direct message with the
                        // template's own position, which is the only remaining route.
                        equipItemEmitted = sent.slice();
                        sent.length = 0;
                    }
                    // `slot` is the explicit escape hatch: the bundle's own _equip sends
                    // ObjectSetPositionMessage {objectUID, position, quantity:1}. Positions
                    // are only used when the caller names one or the item's own template
                    // declares them -- never guessed from the gid.
                    let slotPos = _agentNum(args.slot);
                    if (slotPos == null && typeof args.slot === 'string'
                            && args.slot.toLowerCase() === 'weapon') slotPos = 1;
                    // Removing is equipping's other half, and an occupied slot does not
                    // swap: live 2026-10-29, an ObjectSetPositionMessage for slot 1 left
                    // both items where they were (the recruit weapon still worn, the
                    // tutorial hammer still at position 63). The bundle's own remove
                    // sends the same message with position -1.
                    const removeWanted = args.remove === true || args.unequip === true
                        || slotPos === -1;
                    if (removeWanted) slotPos = -1;
                    if (!wornNow && !removeWanted && slotPos == null && !thrown
                            && sent.length === 0
                            && ttype && ttype.possiblePositions
                            && ttype.possiblePositions.length) {
                        // Live 2026-10-29: the recruit-set ring's equipItem sent nothing
                        // (it can live in another bag) and the caller had no slot, so the
                        // tool failed although the template says exactly where it goes.
                        for (let pp = 0; pp < ttype.possiblePositions.length; pp++) {
                            const posv = Number(ttype.possiblePositions[pp]);
                            if (posv >= 0 && posv <= 16) { slotPos = posv; break; }
                        }
                    }
                    if (!wornNow && !removeWanted && slotPos == null && !thrown
                            && sent.length === 0 && ttype && ttype.id != null) {
                        // The type table does not always say where an item lives (its
                        // `possiblePositions` can be empty), but a sibling of the same
                        // type already worn is the client's own answer for that type.
                        // Live 2026-10-29: 76 refused equips, every one from a type
                        // with no declared positions, while the same slot held another
                        // item of that type.
                        try {
                            const worn = bag2.equippedItems || {};
                            for (const wk in worn) {
                                if (!Object.prototype.hasOwnProperty.call(worn, wk)) continue;
                                const w = worn[wk];
                                const wt = w && ((w.item && w.item.type) || w.type);
                                if (!wt || wt.id == null) continue;
                                if (Number(wt.id) !== Number(ttype.id)) continue;
                                const wp = _agentNum(w.position != null ? w.position : wk);
                                if (wp != null && wp >= 0 && wp <= 16) { slotPos = wp; break; }
                            }
                        } catch (e6d) {}
                    }
                    let via = 'inventoryManager.equipItem';
                    if (!thrown && sent.length === 0 && removeWanted
                            && typeof dmsg === 'function') {
                        dmsg.call(window.dofus, 'ObjectSetPositionMessage',
                            { objectUID: directUid, position: -1, quantity: 1 });
                        via = 'ObjectSetPositionMessage (remove)';
                        sent.push('ObjectSetPositionMessage');
                    }
                    if (!wornNow && !thrown && sent.length === 0 && !removeWanted
                            && slotPos != null && slotPos >= 0 && slotPos <= 16
                            && typeof dmsg === 'function') {
                        dmsg.call(window.dofus, 'ObjectSetPositionMessage',
                            { objectUID: directUid, position: slotPos, quantity: 1 });
                        via = 'ObjectSetPositionMessage';
                        sent.push('ObjectSetPositionMessage');
                    }
                    // Same branch doDefaultAction takes for a usable, non-equippable
                    // item: ObjectUseMessage {objectUID}. The tutorial weapon is granted
                    // this way and the server places it in the weapon slot.
                    if (!thrown && sent.length === 0 && !removeWanted && usable
                            && typeof dmsg === 'function') {
                        dmsg.call(window.dofus, 'ObjectUseMessage', { objectUID: directUid });
                        via = 'ObjectUseMessage';
                        sent.push('ObjectUseMessage');
                    }
                    const data = {
                        object_uid: directUid,
                        equip_item_emitted: equipItemEmitted,
                        worn_now: wornNow,
                        gid: instance.objectGID != null ? Number(instance.objectGID) : null,
                        via: via,
                        usable: usable,
                        messages: sent,
                        equipped_before: equippedBefore,
                        equipped_after: bag2.equippedItems ? Object.keys(bag2.equippedItems) : [],
                        instance_position: instance.position != null ? instance.position : null,
                        bag_has_instance: !!bagObj,
                        has_template: !!template,
                        type_id: ttype && ttype.id != null ? Number(ttype.id) : null,
                        type_category: ttype && ttype.category != null ? Number(ttype.category) : null,
                        possible_positions: ttype && ttype.possiblePositions
                            ? ttype.possiblePositions.slice(0, 16) : null,
                        slot: slotPos,
                        remove: removeWanted || undefined
                    };
                    if (thrown) return _agentResult(false, data, 'equipItem threw: ' + thrown);
                    if (!sent.length) {
                        return _agentResult(false, data, !template
                            ? 'item template is not loaded; pass slot to send ObjectSetPositionMessage directly'
                            : (removeWanted
                                ? 'nothing removed: the client and the direct message both stayed silent'
                                : (usable
                                    ? 'no equip/use path sent a message'
                                    : 'equipItem sent nothing and the item is not usable; pass slot to send ObjectSetPositionMessage directly')));
                    }
                    return _agentResult(true, data);
                }
                let chosen = null;
                for (let p = 0; p < rows.length; p++) {
                    if (wanted != null && Number(rows[p].preset_id) === wanted) { chosen = rows[p]; break; }
                    if (wanted == null && wantedName && rows[p].name
                            && rows[p].name.toLowerCase() === wantedName) { chosen = rows[p]; break; }
                }
                if (chosen == null) {
                    let reason = wanted != null || wantedName ? 'preset_not_found'
                        : (args.object_uid != null ? 'object_uid_invalid' : 'preset_id_required');
                    return _agentResult(false, {
                        reason: reason, presets: rows,
                        object_uid: args.object_uid != null ? Number(args.object_uid) : null,
                        note: reason === 'object_uid_invalid'
                            ? 'object_uid must be numeric (inventory.items[].object_uid)'
                            : 'pass preset_id (or name) from inventory.presets'
                    }, reason === 'preset_not_found'
                        ? 'no saved inventory preset matches ' + (wanted != null ? wanted : args.name)
                        : 'inv.equip needs a saved preset_id, or a numeric object_uid from inventory.items');
                }
                let blocked = false;
                try {
                    blocked = !!(bag && typeof bag.blockPreset === 'function' && bag.blockPreset());
                } catch (e3) {}
                const r = _cmSend('InventoryPresetUseMessage', { presetId: chosen.preset_id });
                return _agentResult(r.ok, {
                    preset_id: chosen.preset_id, name: chosen.name,
                    blocked: blocked, via: 'InventoryPresetUseMessage',
                    presets: rows
                }, r.ok ? null : r.error);
            },
            'ui.tap': function(args) {
                // A press on the client's own UI. The tutorial's UI steps ("Open
                // the Spell Interface", "Open the World Map", "Do the quest book
                // tutorial", "Open the Encyclopaedia") are not packets: the client
                // completes them when its menu button is pressed, and a
                // quest.advance claim on one of their objectives is a disconnect
                // (those objectives are server-counted, see SERVER_TYPES). A menu
                // press is the same event a player produces.
                args = args || {};
                const menu = args.menu == null ? '' : String(args.menu);
                let sel = args.selector == null ? '' : String(args.selector);
                let ctarget = args.client_target == null ? '' : String(args.client_target);
                let nodes = null, target = null;
                if (ctarget) {
                    if (menu || sel) {
                        return _agentResult(false, {
                            client_target: ctarget, menu: menu || null, selector: sel || null
                        }, 'ui.tap takes either client_target or menu/selector, not both');
                    }
                    // `close:<window>` is a window close, not a press: several
                    // tutorial steps *end* on WINDOW_CLOSED (the bestiary and job
                    // steps call pointToWindowCloseButton("grimoire")). Closing
                    // through the client's manager fires the same event the close
                    // button does.
                    if (ctarget.indexOf('close:') === 0) {
                        const closeName = ctarget.slice('close:'.length);
                        if (!/^[A-Za-z]+$/.test(closeName)) {
                            return _agentResult(false, { client_target: ctarget },
                                'close: needs a plain window name');
                        }
                        const closeBefore = _agentOpenWindows();
                        const didClose = _agentCloseWindow(closeName);
                        const closeAfter = _agentOpenWindows();
                        return _agentResult(didClose, {
                            client_target: ctarget, closed: didClose ? closeName : null,
                            open_before: closeBefore, open_windows: closeAfter,
                            changed: JSON.stringify(closeBefore) !== JSON.stringify(closeAfter)
                        }, didClose ? null : 'window "' + closeName + '" is not open');
                    }
                    if (ctarget.indexOf('cell:') === 0) {
                        // Canvas tap on a map cell: graphics with no
                        // interactive entry (door arches, scenery) are only
                        // reachable the way a player's finger reaches them --
                        // through the engine's own tap handler at that cell's
                        // screen position. _tapInteractive resolves whatever
                        // graphic sits under the point (NPC, interactive,
                        // door) exactly as a real tap does.
                        const cellId = _agentNum(ctarget.slice('cell:'.length));
                        if (cellId == null) {
                            return _agentResult(false, { client_target: ctarget },
                                'cell: needs a numeric cell id');
                        }
                        const isoC = window.isoEngine || null;
                        const mrC = isoC && isoC.mapRenderer;
                        let ptC = null;
                        try {
                            if (mrC && typeof mrC.getCellSceneCoordinate === 'function'
                                    && window.foreground
                                    && typeof window.foreground.convertSceneToScreenCoordinate === 'function') {
                                const scC = mrC.getCellSceneCoordinate(cellId);
                                if (scC) {
                                    ptC = window.foreground.convertSceneToScreenCoordinate(scC.x, scC.y);
                                }
                            }
                        } catch (eCellC) { ptC = null; }
                        if (!ptC || ptC.x == null || ptC.y == null
                                || typeof isoC._tapInteractive !== 'function') {
                            return _agentResult(false, { client_target: ctarget, cell: cellId },
                                'the client cannot tap cell ' + cellId + ' right now');
                        }
                        const cellBefore = _agentOpenWindows();
                        let tapOk = false;
                        try { tapOk = isoC._tapInteractive(ptC.x, ptC.y) !== false; }
                        catch (eTapC) { tapOk = false; }
                        const cellAfter = _agentOpenWindows();
                        return _agentResult(tapOk, {
                            client_target: ctarget, cell: cellId,
                            at: { x: Math.round(ptC.x), y: Math.round(ptC.y) },
                            via: 'isoEngine._tapInteractive',
                            open_before: cellBefore, open_windows: cellAfter,
                            changed: JSON.stringify(cellBefore) !== JSON.stringify(cellAfter)
                        }, tapOk ? null : 'the client tap on cell ' + cellId + ' was refused');
                    }
                    // A control the tutorial's own hint code taps by object path
                    // (there is no stable class to select): the fight's challenge
                    // slot, the spell book's upgrade confirm, and every control a
                    // later tutorial's hint helper names (see _agentClientTarget).
                    // A TAP_ANYWHERE scenario step listens for the touchend this
                    // press produces.
                    if (ctarget === 'charac_update') {
                        // The characteristics step ends on CHARAC_UPDATE, which the
                        // window's own Validation button fires *after* spending the
                        // points. Its "+" and confirm have no stable element path, so
                        // this reproduces the button's two effects: spend the points
                        // through the client message char.build already sends, then
                        // fire the condition. While points would remain unspent the
                        // client's button refuses, and so does this.
                        const smc = window.gui && window.gui.scenarioManager;
                        let stepSrc = '';
                        try { stepSrc = String((smc && smc.currentStep
                            && smc.currentStep.executeStart) || ''); } catch (eS) {}
                        if (stepSrc.indexOf('characUpdate') === -1) {
                            return _agentResult(false, { client_target: ctarget },
                                'the current tutorial step does not ask for the characteristics update');
                        }
                        const mainc = window.gui && window.gui.playerData
                            && window.gui.playerData.characters
                            && window.gui.playerData.characters.mainCharacter;
                        const chc2 = mainc && mainc.characteristics;
                        let pts = chc2 ? Number(chc2.statsPoints) : null;
                        if (pts == null || !isFinite(pts)) {
                            return _agentResult(false, { client_target: ctarget },
                                'the character characteristics are not loaded');
                        }
                        let spent = 0, build = null;
                        if (pts > 0) {
                            build = _agentHandlers['char.build']({ stats: true, spells: false });
                            spent = Number(build && build.data && build.data.stats_spent) || 0;
                            if (!build || !build.ok || spent <= 0) {
                                return _agentResult(false, {
                                    client_target: ctarget, stats_points: pts,
                                    error: (build && build.error) || null
                                }, 'could not spend a stat point: '
                                    + String((build && build.error) || 'char.build spent none'));
                            }
                        }
                        let cond = null, condErr = null;
                        try {
                            cond = smc && smc.conditionTypeEnum
                                ? smc.checkCondition(smc.conditionTypeEnum.CHARAC_UPDATE) : null;
                        } catch (eC) { condErr = String(eC); }
                        if (condErr) {
                            return _agentResult(false, {
                                client_target: ctarget, stats_points: pts, stats_spent: spent
                            }, 'could not fire the characteristics condition: ' + condErr);
                        }
                        return _agentResult(true, {
                            client_target: ctarget, stats_points_before: pts,
                            stats_spent: spent, condition_return: cond == null ? null : cond,
                            via: 'StatsUpgradeRequestMessage + CHARAC_UPDATE'
                        });
                    }
                    if (ctarget === 'world') {
                        // The shop chain has a step that advances on TAP_ANYWHERE and
                        // *rewinds* if the market window closes, so its only action is
                        // a real touchend on the game body. wui turns a left-button
                        // mouseup on wBody's root element into dom.touchend, which is
                        // the event this step's own condition watches.
                        const smw = window.gui && window.gui.scenarioManager;
                        let endSrc = '';
                        try { endSrc = String((smw && smw.currentStep
                            && smw.currentStep.endingCondition) || ''); } catch (eE) {}
                        if (endSrc.indexOf('TAP_ANYWHERE') === -1) {
                            return _agentResult(false, { client_target: ctarget },
                                'the current tutorial step does not wait for a tap');
                        }
                        const wbody = window.gui && window.gui.wBody;
                        const wroot = wbody && wbody.rootElement;
                        const wr = wroot && wroot.getBoundingClientRect
                            ? wroot.getBoundingClientRect() : null;
                        if (!wroot || !wr || !wr.width || !wr.height) {
                            return _agentResult(false, { client_target: ctarget },
                                'the game body is not on screen right now');
                        }
                        const openBefore = _agentOpenWindows();
                        _agentUiTap(wroot);
                        const openAfter = _agentOpenWindows();
                        return _agentResult(true, {
                            client_target: ctarget, via: 'wBody mouseup',
                            open_before: openBefore, open_windows: openAfter,
                            changed: JSON.stringify(openBefore) !== JSON.stringify(openAfter)
                        });
                    }
                    if (ctarget === 'craft_drag') {
                        // The job tutorial's add-ingredient step waits for
                        // CRAFT_ITEM_ADDED and *disables slot taps*
                        // (DISABLE_SLOT_TAP), so the only finger path is a drag from
                        // the crafting inventory's first slot onto the crafting
                        // window's ingredient box (bundle:
                        // dragDropItemSlotToCraftActorBox ->
                        // getWindow(craftInv).getStorageFirstSlotForTuto() ->
                        // getWindow("crafting")._mySlotElems).
                        let invNameD = null;
                        try {
                            invNameD = window.gui.playerData.jobs
                                .getCorrectCraftingInventory();
                        } catch (eInvD) { invNameD = null; }
                        const cinvD = invNameD ? _agentOpenWindowObject(invNameD) : null;
                        const craftD = _agentOpenWindowObject('crafting');
                        const srcSlot = cinvD
                            && typeof cinvD.getStorageFirstSlotForTuto === 'function'
                            ? cinvD.getStorageFirstSlotForTuto() : null;
                        const dstBox = craftD && craftD._mySlotElems;
                        const srcEl = srcSlot && (srcSlot.rootElement || srcSlot);
                        const dstEl = dstBox && (dstBox.rootElement || dstBox);
                        if (!srcEl || !dstEl) {
                            return _agentResult(false, {
                                client_target: ctarget,
                                source: !!srcEl, destination: !!dstEl
                            }, 'the crafting inventory slot or the crafting box is not open');
                        }
                        const srd = srcEl.getBoundingClientRect
                            ? srcEl.getBoundingClientRect() : null;
                        const drd = dstEl.getBoundingClientRect
                            ? dstEl.getBoundingClientRect() : null;
                        if (!srd || !srd.width || !srd.height
                                || !drd || !drd.width || !drd.height) {
                            return _agentResult(false, { client_target: ctarget },
                                'the crafting slots are not on screen right now');
                        }
                        const dragSeq = _agentUiDrag(srcEl, dstEl);
                        return _agentResult(true, {
                            client_target: ctarget, via: 'pointer drag',
                            from: dragSeq.from, to: dragSeq.to,
                            open_windows: _agentOpenWindows()
                        });
                    }
                    const cel = _agentClientTarget(ctarget);
                    const cr = cel && cel.getBoundingClientRect ? cel.getBoundingClientRect() : null;
                    if (!cel || !cr || !cr.width || !cr.height) {
                        return _agentResult(false, {
                            client_target: ctarget, present: !!cel
                        }, 'the client target "' + ctarget + '" is not on screen right now');
                    }
                    target = cel;
                    nodes = [cel];
                } else {
                    if (menu) {
                        if (!/^[A-Za-z]+$/.test(menu)) {
                            return _agentResult(false, { menu: menu },
                                'menu must be a plain name such as Spell or Book');
                        }
                        sel = '.menuIcon' + menu;
                    }
                    if (!sel) return _agentResult(false, null, 'ui.tap needs menu, selector or client_target');
                    try { nodes = document.querySelectorAll(sel); }
                    catch (eSel) { return _agentResult(false, { selector: sel }, 'bad selector: ' + eSel); }
                    const index = Math.max(0, Math.floor(_agentNum(args.index) || 0));
                    let visible = 0;
                    for (let i = 0; i < nodes.length; i++) {
                        const el = nodes[i];
                        const r = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
                        if (!r || !r.width || !r.height) continue;
                        if (visible === index) { target = el; break; }
                        visible += 1;
                    }
                    if (!target) {
                        return _agentResult(false, { selector: sel, matches: nodes.length },
                            'no visible element matches "' + sel + '"');
                    }
                }
                let before = _agentOpenWindows();
                // Some steps complete on the window *loading*, not on the press
                // (the tutorial's shop step ends on SHOP_LOADED, fired when the
                // shop opens and its articles arrive). A window left open from an
                // earlier step makes the next press a no-op the step never sees,
                // so the caller can name windows to close first — the names come
                // from the client's own mapping (`shopBtn` -> open("market")).
                const closed = [];
                if (args.close_first) {
                    const want = Object.prototype.toString.call(args.close_first) === '[object Array]'
                        ? args.close_first : [args.close_first];
                    for (let ci = 0; ci < want.length; ci++) {
                        const wname = String(want[ci] == null ? '' : want[ci]);
                        if (wname && _agentCloseWindow(wname)) closed.push(wname);
                    }
                    if (closed.length) before = _agentOpenWindows();
                }
                _agentUiTap(target);
                const after = _agentOpenWindows();
                const result = {
                    selector: ctarget ? null : sel, menu: menu || null,
                    client_target: ctarget || null, matches: nodes.length,
                    class: String(target.className || '').slice(0, 80),
                    open_before: before, open_windows: after,
                    changed: JSON.stringify(before) !== JSON.stringify(after)
                };
                if (args.close_first) result.closed_before = closed;
                let cycle = _agentNum(args.cycle_ms);
                if (args.cycle && (cycle == null || cycle <= 0)) cycle = 1200;
                if (args.cycle && cycle > 0) {
                    // Press, then press again only if the window set really
                    // changed. The check runs a beat later so a window the
                    // client opens on the next frame is seen too; a press that
                    // opened nothing (a disabled icon) must not be repeated,
                    // and the step completes on the close, which is why the
                    // press has to be given back.
                    setTimeout(function () {
                        try {
                            const now = _agentOpenWindows();
                            if (JSON.stringify(now) === JSON.stringify(before)) return;
                            if (target && target.isConnected !== false) _agentUiTap(target);
                        } catch (e2) {}
                    }, cycle);
                    result.cycle_ms = cycle;
                }
                return _agentResult(true, result);
            },
            'ui.icons': function(args) {
                // What the player can press on the menu bar right now. The planner
                // picks a menu by the surface a step names; this reports the list
                // the client itself built rather than a hardcoded guess.
                args = args || {};
                const out = _agentMenuIcons();
                return _agentResult(true, { icons: out, count: out.length,
                                            open_windows: _agentOpenWindows() });
            },
            'shop.buy': function(args) {
                // The tutorial's free pack is bought through the client's *fake*
                // shop: with ENABLE_FAKE_SHOP (behaviour 16 in this build) the
                // article's hard-price button does not charge anything -- it makes
                // the client emit FAKE_SHOP_BUY and the scenario sends the
                // QuestObjectiveValidationMessage itself (bundle: the purchase
                // handler's fake branch -> checkCondition(FAKE_SHOP_BUY)).
                // Outside that mode the same button starts a real-currency
                // purchase through an account confirm window, which this tool
                // must never press by itself.
                args = args || {};
                const which = String(args.which == null ? 'first' : args.which).toLowerCase();
                if (which !== 'first') {
                    // The schema documents 'first' because that is the only article
                    // the tutorial's fake category carries; accepting another value
                    // and buying the first anyway would be a lie in the result.
                    return _agentResult(false, { which: which },
                        "shop.buy buys the first article only ('first'); '" + which
                        + "' is not selectable on this build");
                }
                const manager = window.gui && window.gui.scenarioManager;
                let fake = false;
                try {
                    fake = !!(manager && typeof manager.isBehaviourEnabled === 'function'
                              && manager.isBehaviourEnabled(16));
                } catch (eFake) { fake = false; }
                let win = null;
                try {
                    const wm = _agentWindowManager();
                    win = wm && typeof wm.getWindow === 'function' ? wm.getWindow('market') : null;
                } catch (eWin) { win = null; }
                const opened = !!(win && win.openState);
                if (!fake) {
                    return _agentResult(false, {
                        fake_shop: false, window_open: opened,
                        open_windows: _agentOpenWindows()
                    }, 'the client does not have the tutorial fake shop enabled; '
                        + 'this button would start a real-currency purchase');
                }
                if (!opened) {
                    return _agentResult(false, { fake_shop: true, window_open: false },
                        'the shop window is not open; open it first');
                }
                let article = null, buttons = null;
                try {
                    const tab = win.tabs && typeof win.tabs.getFirstTab === 'function'
                        ? win.tabs.getFirstTab() : null;
                    article = tab && tab.target && typeof tab.target.getFirstArticle === 'function'
                        ? tab.target.getFirstArticle() : null;
                    buttons = article && typeof article.getButtons === 'function'
                        ? article.getButtons() : null;
                } catch (eArt) { article = null; buttons = null; }
                if (!article || !buttons || !buttons.hardButton) {
                    // The fake shop loads its articles after the window opens
                    // (the medal image is preloaded first), so "no article yet" is
                    // a state the caller should retry, not a broken plan.
                    return _agentResult(false, {
                        fake_shop: true, window_open: true, article: !!article,
                        buttons: buttons ? Object.keys(buttons) : []
                    }, 'the shop has no article to buy yet (the fake shop is still '
                        + 'loading its list)');
                }
                const target = buttons.hardButton;
                const el = target && (target.rootElement || target);
                const seen = {
                    article_id: article.id != null ? article.id : null,
                    button: 'hardButton',
                    open_before: _agentOpenWindows()
                };
                if (!el || typeof el.getBoundingClientRect !== 'function') {
                    return _agentResult(false, seen,
                        'the article button has no element to press on this build');
                }
                _agentUiTap(el);
                seen.open_windows = _agentOpenWindows();
                return _agentResult(true, seen);
            },
            // Close the top-most open window/popup: dialog, shop, result screen,
            // or any overlay. Uses the client's own window manager close (×)
            // button; with no name it closes the focused/top window. A window
            // already closed is a no-op.
            'ui.close_window': function(args) {
                args = args || {};
                const name = args.window == null ? null : String(args.window);
                let closed = false, closedName = null;
                if (name) {
                    const before = _agentOpenWindows();
                    closed = _agentCloseWindow(name);
                    closedName = closed ? name : null;
                    return _agentResult(closed, {
                        window: closedName, open_before: before,
                        open_windows: _agentOpenWindows(),
                        changed: JSON.stringify(before) !== JSON.stringify(_agentOpenWindows())
                    }, closed ? null : 'window "' + name + '" is not open');
                }
                // No name: close the focused/top window the player would close.
                const mgr = _agentWindowManager();
                let topWin = null, topName = null;
                try {
                    const list = mgr && typeof mgr.getOpenWindows === 'function'
                        ? mgr.getOpenWindows() : null;
                    if (list && list.length) {
                        topName = String(list[0]);
                        topWin = typeof mgr.getWindow === 'function'
                            ? mgr.getWindow(topName) : null;
                    }
                } catch (eMgr) {}
                if (!topWin || !topWin.openState) {
                    return _agentResult(false, { window: null,
                        open_windows: _agentOpenWindows() },
                        'no open window to close');
                }
                const before = _agentOpenWindows();
                try { mgr.close(topName); closed = true; closedName = topName; }
                catch (eClose) { closed = false; }
                return _agentResult(closed, {
                    window: closedName, open_before: before,
                    open_windows: _agentOpenWindows(),
                    changed: JSON.stringify(before) !== JSON.stringify(_agentOpenWindows())
                }, closed ? null : 'could not close window "' + topName + '"');
            },
            // Accept the top-most open result window: press its validate (OK/Accept)
            // button, the same button trade windows expose, to settle a confirmation
            // or apply a window's choices.
            'ui.accept_window': function(args) {
                args = args || {};
                const name = args.window == null ? null : String(args.window);
                const win = name ? _agentOpenWindowObject(name) : null;
                if (!win) {
                    return _agentResult(false, { window: name },
                        'window "' + (name || '') + '" is not open');
                }
                let btn = null, via = null;
                try { btn = typeof win.getValidateBtn === 'function'
                    ? win.getValidateBtn() : null; via = 'getValidateBtn'; } catch (eBtn) {}
                if (!btn) {
                    // Some windows expose confirm/ok/apply instead of validate.
                    for (const kind of ['getConfirmBtn', 'getOkBtn', 'getApplyBtn']) {
                        try { btn = typeof win[kind] === 'function' ? win[kind]() : null; via = kind; }
                        catch (e) {}
                        if (btn) break;
                    }
                }
                const el = btn && (btn.rootElement || btn);
                const before = _agentOpenWindows();
                if (!el || typeof el.getBoundingClientRect !== 'function') {
                    return _agentResult(false, { window: name, via: via,
                        open_windows: before },
                        'window "' + name + '" has no accept button to press');
                }
                _agentUiTap(el);
                return _agentResult(true, { window: name, via: via,
                    open_windows: _agentOpenWindows(),
                    changed: JSON.stringify(before) !== JSON.stringify(_agentOpenWindows()) });
            },
            // Press Escape once (keydown + keyup on the document), the way a player
            // would: closes dialogs, popups, result screens and most overlays.
            'ui.press_escape': function() {
                const before = _agentOpenWindows();
                try {
                    const doc = document;
                    const init = { bubbles: true, cancelable: true, key: 'Escape',
                                  code: 'Escape', keyCode: 27, which: 27 };
                    doc.dispatchEvent(new KeyboardEvent('keydown', init));
                    doc.dispatchEvent(new KeyboardEvent('keyup', init));
                } catch (eKey) { return _agentResult(false, { pressed: false },
                    'could not dispatch Escape: ' + String(eKey)); }
                return _agentResult(true, { pressed: true,
                    open_windows: _agentOpenWindows(),
                    changed: JSON.stringify(before) !== JSON.stringify(_agentOpenWindows()) });
            },
            'tap.interactive': function(args) {
                args = args || {};
                const list = _interactives();
                const elemId = _agentNum(args.element_id != null ? args.element_id : args.elem_id);
                const skill = _agentNum(args.skill_id != null ? args.skill_id : args.skill_uid);
                const cell = _agentNum(args.cell);
                let target = null;
                for (let i = 0; i < list.length; i++) {
                    const el = list[i];
                    if (elemId != null && Number(el.elemId) !== elemId) continue;
                    if (cell != null && Number(el.cell) !== cell) continue;
                    if (skill != null && Number(el.skillInstanceUid) !== skill
                            && el.enabled_skills.indexOf(skill) === -1
                            && el.disabled_skills.indexOf(skill) === -1) continue;
                    target = el;
                    break;
                }
                const visible = list.slice(0, 20).map(function (el) {
                    return { elem_id: el.elemId, skill_uid: el.skillInstanceUid, cell: el.cell,
                             name: el.name, enabled: el.enabled_skills };
                });
                if (target == null) {
                    return _agentResult(false, {
                        reason: args.name ? 'name_not_readable' : 'element_not_found',
                        elements: visible
                    }, args.name
                        ? 'tap.interactive cannot match an element by name on this build; pass element_id or cell'
                        : 'no visible interactive element matches the requested id/cell/skill');
                }
                let useSkill = skill != null ? skill : target.skillInstanceUid;
                if (useSkill == null) {
                    // No skill anywhere on the element (measured live: 513208 on
                    // 145490432 has enabledSkills [] and elementTypeId -1 in both
                    // renderer lists, yet it is that map's only element). The
                    // client's own tap path for a skill-less interactive is the
                    // contextual menu (_tapInteractive in the bundle): open it at
                    // the element's screen position and let the caller press
                    // whatever entry it offers, instead of refusing outright.
                    const ie0 = window.isoEngine || null;
                    const rawEl = ie0 && ie0.mapRenderer && ie0.mapRenderer.interactiveElements
                        ? ie0.mapRenderer.interactiveElements[target.elemId] : null;
                    const gui0 = window.gui || null;
                    let menuAt = null;
                    try {
                        if (rawEl && gui0 && typeof gui0.openContextualMenu === 'function'
                                && ie0.mapRenderer.getCellSceneCoordinate
                                && window.foreground
                                && typeof window.foreground.convertSceneToScreenCoordinate === 'function') {
                            const sc = ie0.mapRenderer.getCellSceneCoordinate(Number(target.cell));
                            if (sc) {
                                const pt = window.foreground.convertSceneToScreenCoordinate(sc.x, sc.y);
                                if (pt && pt.x != null && pt.y != null) {
                                    gui0.openContextualMenu('interactive', rawEl, { x: pt.x, y: pt.y });
                                    menuAt = { x: Math.round(pt.x), y: Math.round(pt.y) };
                                }
                            }
                        }
                    } catch (eMenu) { menuAt = null; }
                    if (menuAt) {
                        return _agentResult(true, {
                            elem_id: target.elemId, cell: target.cell,
                            reason: 'skill_uid_required', via: 'contextualMenu',
                            menu_at: menuAt, unverified: true, elements: visible
                        }, null);
                    }
                    return _agentResult(false, {
                        elem_id: target.elemId, cell: target.cell,
                        reason: 'skill_uid_required', elements: visible
                    }, 'interactive element ' + target.elemId + ' has no skillInstanceUid; pass skill_uid');
                }
                // Zaap terminal: the generic use path below sends
                // InteractiveUseRequestMessage and the server accepts it, but
                // no window ever opens. The client's zaap flow is
                // ZaapOpenDialogRequestMessage -> ZaapListMessage ->
                // teleporterList window (bundle teleporterListWindow
                // .defaultOpenAction, which also sets the listen flag).
                // Detect it by the teleporter table, NOT by skill id: skill
                // 184 is generic object use (measured live: element 513196 on
                // 145490435 carries it and using it walks through the inn
                // door). getTeleporter(posX, posY) answers only once a
                // ZaapListMessage has populated the table, so the first-ever
                // zaap use still takes the generic path below.
                let isZaapEl = false;
                try {
                    const tdChk = window.gui && window.gui.playerData
                        && window.gui.playerData.teleporterData;
                    const posChk = window.gui && window.gui.playerData
                        && window.gui.playerData.position;
                    const coordsChk = posChk && (posChk.coordinates || posChk);
                    if (tdChk && typeof tdChk.getTeleporter === 'function'
                            && coordsChk && coordsChk.posX != null
                            && coordsChk.posY != null) {
                        const tp = tdChk.getTeleporter(coordsChk.posX, coordsChk.posY);
                        isZaapEl = !!(tp && tp.mapId != null);
                    }
                } catch (eZaapDetect) { isZaapEl = false; }
                if (isZaapEl) {
                    // Destination chosen: the window's Confirm button sends
                    // TeleportRequestMessage{teleporterType, mapId} from the
                    // selection the row tap recorded (bundle buttonOk). The
                    // rows are a virtualized table with no DOM nodes to tap
                    // (measured live), so resolve the wiring directly: the
                    // entry must exist in the server-sent zaap list, and the
                    // packet sent is exactly the button's.
                    const destId = _agentNum(args.teleport_map_id != null
                        ? args.teleport_map_id : args.map_id);
                    if (destId != null) {
                        const tdDest = window.gui && window.gui.playerData
                            && window.gui.playerData.teleporterData;
                        const listDest = (tdDest && Object.prototype.toString.call(tdDest.zaapList) === '[object Array]')
                            ? tdDest.zaapList : [];
                        let entryDest = null;
                        for (let di = 0; di < listDest.length; di++) {
                            if (Number(listDest[di] && listDest[di].mapId) === Number(destId)) {
                                entryDest = listDest[di];
                                break;
                            }
                        }
                        if (!entryDest) {
                            return _agentResult(false, {
                                elem_id: target.elemId, teleport_map_id: destId,
                                available: listDest.slice(0, 20).map(function (z) {
                                    return z && z.mapId != null ? Number(z.mapId) : null;
                                })
                            }, 'map ' + destId + ' is not in the server-sent zaap list');
                        }
                        const tpRes = _cmSend('TeleportRequestMessage', {
                            teleporterType: entryDest.type,
                            mapId: entryDest.mapId
                        });
                        return _agentResult(tpRes.ok, {
                            elem_id: target.elemId, cell: target.cell,
                            teleport_map_id: destId,
                            teleporter_type: entryDest.type,
                            via: 'TeleportRequestMessage', elements: visible
                        }, tpRes.ok ? null : tpRes.error);
                    }
                    let myCellZ = null;
                    try {
                        const uaZ = window.isoEngine && window.isoEngine.actorManager
                            && window.isoEngine.actorManager.userActor;
                        myCellZ = uaZ && uaZ.cellId != null ? Number(uaZ.cellId) : null;
                    } catch (eCellZ) {}
                    const sendZaapDialog = function () {
                        try {
                            const td0 = window.gui && window.gui.playerData
                                && window.gui.playerData.teleporterData;
                            if (td0 && typeof td0.setListenToZaapListMessage === 'function') {
                                td0.setListenToZaapListMessage(true);
                            }
                        } catch (eTd) {}
                        // Use first, then ask for the dialog, in the graphic
                        // tap's order; the return reports the dialog send.
                        _cmSend('InteractiveUseRequestMessage',
                            { elemId: target.elemId, skillInstanceUid: useSkill });
                        return _cmSend('ZaapOpenDialogRequestMessage', {});
                    };
                    // Already beside the terminal? Send now, like
                    // _useInteractive's neighbour check. Re-walking from a
                    // beside cell can route across a door cell and leave the
                    // map mid-sequence (measured live on 145490435).
                    const cellZ = Number(target.cell);
                    const besideOffsets = [-15, -14, -13, -1, 1, 13, 14, 15];
                    const alreadyBeside = myCellZ != null
                        && besideOffsets.some(function (off) {
                            return Number(myCellZ) + off === cellZ;
                        });
                    const walkStateZ = alreadyBeside
                        ? (sendZaapDialog(), 'already_beside')
                        : _agentWalkCell(cellZ, true, function () {
                            sendZaapDialog();
                        });
                    return _agentResult(walkStateZ !== 'unavailable', {
                        elem_id: target.elemId, skill_instance_uid: useSkill,
                        cell: target.cell, my_cell: myCellZ,
                        via: 'teleporterList (ZaapOpenDialogRequestMessage)',
                        unverified: true, elements: visible
                    }, walkStateZ === 'unavailable'
                        ? 'isoEngine._movePlayerOnMap unavailable' : null);
                }
                let myCell = null;
                try {
                    const ua = window.isoEngine && window.isoEngine.actorManager
                        && window.isoEngine.actorManager.userActor;
                    myCell = ua && ua.cellId != null ? Number(ua.cellId) : null;
                } catch (eCell) {}
                // `isoEngine.useInteractive` is the client's own tap path: it orients,
                // walks to the element when it is not adjacent, then sends
                // InteractiveUseRequestMessage. Sending the message from afar only
                // produced a silent server-side refusal.
                let via = null;
                let r = null;
                try {
                    const ie = window.isoEngine;
                    if (ie && typeof ie.useInteractive === 'function'
                            && ie.mapRenderer && ie.mapRenderer.identifiedElements
                            && ie.mapRenderer.identifiedElements[target.elemId]) {
                        ie.useInteractive(target.elemId, useSkill);
                        via = 'isoEngine.useInteractive';
                        r = { ok: true };
                    }
                } catch (eUse) { r = null; via = null; }
                if (!r) {
                    r = _cmSend('InteractiveUseRequestMessage',
                        { elemId: target.elemId, skillInstanceUid: useSkill });
                    via = 'InteractiveUseRequestMessage';
                }
                return _agentResult(r.ok, {
                    elem_id: target.elemId, skill_instance_uid: useSkill,
                    cell: target.cell, my_cell: myCell, via: via,
                    elements: visible
                }, r.ok ? null : r.error);
            },
            'hdv.prices': function(args) {
                return _agentMarketCapture(args || {});
            },
            'market.capture': function(args) {
                return _agentMarketCapture(args || {});
            }
        };

        const _agentDirectiveAliases = {
            'SAFE_STOP': 'safe.stop', 'FARM_START': 'farm.start', 'FARM_STOP': 'farm.stop',
            'AUTO_JOIN_COMBAT': 'fight.join', 'PASS_TURN': 'fight.pass',
            'FIGHT_STATE': 'fight.state', 'FOLLOW': 'nav.follow',
            'INV_LIST': 'inv.list', 'INV_SELL': 'inv.sell', 'HDV_SCAN': 'hdv.scan',
            'HDV_LIST': 'hdv.list', 'HDV_BUY': 'hdv.buy', 'HDV_PRICES': 'hdv.prices',
            'INV_EQUIP': 'inv.equip', 'INTERACTIVE': 'tap.interactive',
            'MARKET_CAPTURE': 'market.capture', 'CHARACTER_REPORT': 'debug.character',
            'ITEM_DB': 'debug.itemdb', 'EFFECT_DB': 'debug.effectdb',
            'CHAT_SAY': 'chat.say', 'STATE_SNAPSHOT': 'state.snapshot',
            'QUEST_ADVANCE': 'quest.advance', 'CHAR_BUILD': 'char.build',
            'UI_TAP': 'ui.tap', 'UI_ICONS': 'ui.icons', 'SHOP_BUY': 'shop.buy',
            'UI_CLOSE_WINDOW': 'ui.close_window', 'UI_ACCEPT_WINDOW': 'ui.accept_window',
            'UI_PRESS_ESCAPE': 'ui.press_escape'
        };

        window.__agentDirective = function(payload) {
            try {
                if (typeof payload === 'string') payload = JSON.parse(payload);
                payload = payload || {};
                // Validate against the generated contract when the host injected it.
                // Optional on purpose: the page must still work when only this script
                // was loaded, and the host already refuses a malformed envelope.
                if (window.DofusContracts && typeof window.DofusContracts.validateBridgeDirective === 'function') {
                    const contractErrors = window.DofusContracts.validateBridgeDirective(payload);
                    if (contractErrors.length) {
                        return _agentResult(false, null, 'invalid directive: ' + contractErrors.join('; '));
                    }
                }
                let key = payload.tool ? String(payload.tool).toLowerCase() : '';
                if (!key && payload.directive) {
                    key = _agentDirectiveAliases[String(payload.directive).toUpperCase()] || '';
                }
                console.log('[AgentBridge] directive:', key || payload.directive, payload);
                // A directive arriving IS the automation driving this client, so clear
                // the client's own inactivity countdown right here. The 20 s keep-alive
                // timer is gated on `aiRunning`, a flag the host pushes only when its
                // own view of the answer changes -- and a page reload resets the page's
                // copy to false while the loop keeps running. The gate then stayed shut
                // and the vanilla AFK timer reached dofus.disconnect("INACTIVITY") ten
                // minutes into a live run (measured 2026-10-27).
                try { window.__agentMarkActivity('directive'); } catch (eAct) {}
                const handler = _agentHandlers[key];
                if (!handler) return _agentResult(false, null, 'no client handler for tool "' + key + '"');
                const args = Object.assign({}, payload.args || {});
                Object.defineProperty(args, '__action_id', {
                    value: payload.id == null ? null : String(payload.id)
                });
                return handler(args);
            } catch(err) {
                return _agentResult(false, null, err.toString());
            }
        };
        // One renderer round-trip for the host: run the directive and read the
        // post-action snapshot in the same script turn. The bridge used to make
        // two ExecuteScriptAsync calls per action (one for the directive, one
        // for the snapshot), paying the WebView2 IPC twice and exposing a
        // window where the world changed between them. The returned envelope is
        // the exact JSON the bridge used to assemble in C#.
        window.__agentDirectiveWithSnapshot = function(request) {
            request = request || {};
            let result = null;
            let error = null;
            try {
                result = window.__agentDirective(request.payload || {});
            } catch (err) {
                error = String(err);
            }
            let snapshot = null;
            try {
                snapshot = window.__agentSnapshot ? window.__agentSnapshot() : null;
            } catch (err) {
                snapshot = null;
            }
            let embedded = result;
            if (typeof result === 'string') {
                try { embedded = JSON.parse(result); } catch (e) { embedded = result; }
            }
            const envelope = {
                ok: error === null,
                id: request.id == null ? null : request.id,
                target: request.target == null ? null : request.target,
                result: embedded,
                snapshot: snapshot
            };
            if (error !== null) envelope.error = error;
            return JSON.stringify(envelope);
        };
        // The host pushes the AI loop's state here so the badge reflects reality
        // rather than whatever the page last assumed. Three answers, not two: on,
        // waiting for the client to be ready, off -- the same three the row's
        // toggle cell paints, from the same host-side pair of facts.
        try {
            window.__aiState = function(running, text, waiting) {
                if (window.__FarmBot && window.__FarmBot.setAiState) {
                    window.__FarmBot.setAiState(running, text, waiting);
                }
            };
        } catch (e) {}

        console.log('[AgentBridge] directive bus ready');
        // Ask the host what it actually thinks about THIS instance. Its push is
        // diffed host-side, so a page that reloads mid-run comes back at its own
        // default -- badge off, keep-alive gate shut -- while the loop driving it is
        // still alive. One question on startup makes that state self-healing.
        try {
            if (window.chrome && window.chrome.webview) {
                window.chrome.webview.postMessage({ type: 'AI_REQUEST', action: 'state' });
            }
        } catch (eAsk) {}
    } catch(e) {}

    // 20b. F11 fullscreen bridge: WebView2 never handles F11 itself, so the
    // page forwards it to the C# host (TOGGLE_FULLSCREEN) which toggles the
    // window borderless fullscreen on the screen it currently sits on.
    try {
        window.addEventListener('keydown', function(e) {
            if (e.key === 'F11' || e.keyCode === 122) {
                e.preventDefault();
                e.stopPropagation();
                if (window.chrome && window.chrome.webview) {
                    window.chrome.webview.postMessage({ type: 'TOGGLE_FULLSCREEN' });
                }
            }
        }, true);
    } catch(e) {}

    // 20c. (removed) A shortcutBarManager stub lived here for one build. It was a
    // mistake: making the manager look present defeated the guard in patch 0, so
    // resizeWideScreen ran against a half-built GUI and threw on
    // menuBar.computeMinimumSize. The guard in the bundle now checks menuBar too;
    // nothing should fake that object into existence.


})();
