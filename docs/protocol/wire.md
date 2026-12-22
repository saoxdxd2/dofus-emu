# wire — framing and message contract (Dofus Touch 1.75)

Sources: `proto/framing.md` (measured wire layout), `proto/contract.md`
(message contract, zero-traffic extraction), `proto/wire_read.py`,
`proto/decode.py`, `proto/messages.json`, `proto/enums.json`, root
`msgids.json`. Detailed handshake narrative lives in `proto/contract.md`;
this file covers the framing layout, the readers, and the message counts.

## Record framing (the `wire/` capture format)

`proto/wire_read.py` reads the app's own append-only capture, not raw network
WebSocket bytes:

```
wire/<instance>/index.jsonl        JSONL; first line header; one row per frame
wire/<instance>/server.bin         concatenated binary records (direction=server)
wire/<instance>/client.bin         concatenated binary records (direction=client)
```

Record layout (confirmed against `proto/wire_read.py`,
`tools/test_export_wire.py`, `tools/export_wire.py`, replayed fixtures):

```
+--------+---------------------+-----------------+
| kind   | length (u32 BE)    | payload         |
| 1 byte | 4 bytes            | `length` bytes  |
+--------+---------------------+-----------------+
```

- `kind` byte: `1` = text, `2` = binary. `wire_read.py` reads but discards
  `kind`; decoding uses `index.jsonl`'s `kind` field (`"text"`/`"binary"`).
  The kind byte's own value is not re-validated against the index.
- `length`: big-endian u32 payload length (`int.from_bytes(head[1:5], "big")`).
- Integrity: `read_record` verifies `len == length` and
  `sha256(payload) == index.sha256`, else skips — a truncated tail after a
  kill -9 is ignored rather than decoded as a frame.
- `index.jsonl` row fields: `seq, direction, kind, offset, length, sha256, ts,
  socket, message, generation`; binary frames base64 with `raw_encoding`.
  Header row: `_header: true`, `schema: "wire-index-v1"`, `client_version`.
  Fixture provenance flag: `synthetic` (false = real capture).
- Ticket hygiene (`tools/export_wire.py`): full WS URL (carries ticket) goes
  to `session.local.json` only; `index`/`frames` keep redacted URL.

Payloads:

- `kind=text`: UTF-8 JSON (`decode.py` `json.loads`, fallback `_text`).
- `kind=binary`: raw bytes; `decode.py` emits `{_binary, hex, len}`. No
  protocol message in 1.75 was observed binary; the binary path is supported
  but unexercised.

## Transport reality

Transport = Primus. Primus has its own framing; raw WebSocket bytes are
consumed inside Primus before Dofus sees `_messageType`. The `wire/`
`kind + u32BE length + payload` layout is the post-parse app capture, NOT raw
Primus WS. Raw WS framing is not recoverable offline (instance module-scoped;
no eval; no raw capture; no prod). `capture/collector.js` appends to `wire/`
in the same format (marked UNVERIFIED in its own header; referenced by
`tools/export_wire.py`); `wire/real/` holds real captures, `wire/fixtures/`
replay fixtures.

## Message name location

- Server -> client: `_messageType` inside payload, wrapped in a
  `messageSequence` envelope: `{_messageType: "messageSequence", sequence:
  [{_messageType: ...}, ...]}`.
- Client -> server Dofus message: Primus envelope
  `{"call": "sendMessage", "data": {"type": "<Name>", "data": {...}}}`; name =
  `data.type || data._messageType`; payload = `data.data`.
- Primus-level (NOT `_messageType` protocol messages): `connecting`, `login`
  (`{username, token, salt, key}`), `send:login`, `disconnecting`, `open`,
  `pingSession`. These ride alongside protocol messages.

## Readers

`proto/wire_read.py` — frame dump/inspection:

```
python3 proto/wire_read.py --instance <name> [--limit N] [--hex]
    [--require-real] [--synthetic {any,only,exclude}]
```

`--require-real` fails unless real (`synthetic=false`) captures exist (M1a-2
provenance gate); `--synthetic` filters by fixture provenance.

`proto/decode.py` — decodes captured frames into `play_<instance>.jsonl`:

```
python3 proto/decode.py --instance <name> [--limit N]
```

- Reads `wire/<instance>/index.jsonl` + direction `.bin` files.
- Parses Primus/Dofus JSON envelopes when present; falls back to raw
  text/binary (`parse_payload`).
- `extract_messages` resolves the three envelope shapes above.
- Resolves message name against `proto/messages.json`; unknown names go to
  `unknown.jsonl` and are appended to `messages.json` as runtime-observed
  stubs so every decoded frame round-trips through the schema
  (`observe_fields` / `ensure_schema`).
- Every decoded line keeps `raw_sha256` for re-derivation when the schema
  improves (`decode_instance`).

## Message catalog

`proto/messages.json` — the message schema:

- Header: `format: dofus-touch-messages-v1`, `client_version: e2725d96ce82`,
  extracted `2026-12-01T16:52:49.102Z` from `client/beautified/script.js`
  (source sha256 `4857da45c05727a466007045eab65ecbd52e9ea7ddc48418e0ee28dcda45d2df`),
  extractor `proto/extract_protocol.js`.
- Counts: **843 messages**; `client_only` 252, `server_only` 569, `both` 0,
  `without_fields` 617.
- Row shape: `id`, `id_kind: "wire_name"`, `name`, `direction`, `fields[]`,
  `observed_send_sites`, `observed_handler_sites`, source locations.

`msgids.json` (repo root) — the id model:

- `build: 1.75.0`, `id_model: wire_name`, `numeric_ids: false`, `count: 843`,
  `byName` 843 entries, sha256
  `bba04558f17e29ce3800e9fb9283b63db58550ec8175dc44d734c8d280d60e26`,
  canonical form = `JSON.stringify(byName, keys sorted ascending, compact, no
  spaces)`.
- **Message id = wire name. No numeric ids.**

`proto/enums.json` — enum catalog; the `enums` collection is currently empty
(0 entries); header + note only.

## Handshake (summary — full spec in proto/contract.md)

Two connections. Login connection: `open` -> `connecting`; `ProtocolRequired`
inbound (logged, not blocking); `HelloConnectMessage{salt, key}` -> `login`
(Primus `send`, not `_messageType`; salt+key echoed plain, no app-level
crypto); `IdentificationSuccessMessage` / `IdentificationSuccessWithLoginTokenMessage`;
`ServersListMessage` -> `ServerSelectionMessage{serverId}` ->
`SelectedServerDataMessage{ticket, address, port, _access, ...}`. Game
connection (separate listener at the `_access` address:port): `open` ->
`connecting{address, port, id}`; `ProtocolRequired`; `HelloGameMessage` ->
`AuthenticationTicketMessage{ticket, lang}`; `CharactersListRequestMessage` ->
`CharactersListMessage`; `CharacterSelectionMessage{id}` /
`CharacterFirstSelectionMessage{id, doTutorial}` -> `CharacterSelectedSuccessMessage`.
`IdentificationMessage` is absent from 1.75. `BasicPingMessage{quiet}` ->
`BasicPongMessage{quiet}` + `sendPing`.