"""Extract the static quest-dialog structure the game data actually carries.

The quest tables reference dialogs but do not contain a dialog TREE: which
replies the server shows for a message, and where each reply leads, is decided
server-side and pushed per session in NpcDialogQuestionMessage{messageId,
visibleReplies} (client/beautified/script.js:71483-71488). What the static
data DOES carry, and what this tool extracts:

  class_QuestSteps.json      step.dialogId      -> the message the dialog opens on
  class_QuestObjectives.json objective.dialogId -> per-objective dialog (rare)
  class_Npcs.json            npc.dialogMessages -> messageId -> textId map
                             npc.dialogReplies  -> replyId  -> textId map
  text.db (recon/static)     textId -> localized text (lang='en')

So for every quest step with a dialog signal this sidecar records: the entry
message (id, text, owning NPC(s)) and the owning NPC(s)' full static reply
inventory (replyId -> text) — the vocabulary a dialog policy can pick from.
The edges (which reply was actually offered, which message followed) are NOT
here; they only exist in live captures (observation.dialog / observation.
last_talk in trajectories/*.jsonl).

Nothing is invented: unresolved ids stay null and are counted in the census.

Output: data/game_graph/quest_dialog.jsonl (one row per quest step with a
dialog signal), census on stdout.

Run: python3 tools/extract_quest_dialog.py [--out PATH] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
RAW = REPO / "recon" / "static" / "raw"
TEXT_DB = REPO / "text.db"
OUT = ROOT / "data" / "game_graph" / "quest_dialog.jsonl"


def load_class(name: str) -> dict:
    return json.loads((RAW / name).read_text(encoding="utf-8", errors="replace"))


def load_texts(lang: str = "en") -> dict:
    """textId -> text, from the client's own text store (read-only)."""
    if not TEXT_DB.is_file():
        return {}
    con = sqlite3.connect(f"file:{TEXT_DB}?mode=ro", uri=True)
    try:
        return {int(i): v for i, v in con.execute(
            "SELECT id, value FROM text WHERE lang=?", (lang,))}
    finally:
        con.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry-run", action="store_true", help="census only, no write")
    args = ap.parse_args()

    quests = load_class("class_Quests.json")
    steps = load_class("class_QuestSteps.json")
    objectives = load_class("class_QuestObjectives.json")
    npcs = load_class("class_Npcs.json")
    npc_messages = load_class("class_NpcMessages.json")
    texts = load_texts()

    # messageId -> [(npc_id, textId)]  (the message-id space is shared; an id
    # can be owned by more than one NPC — keep every owner, in npc id order)
    msg_owners = defaultdict(list)
    # npc_id -> {replyId: textId}
    npc_replies = {}
    npc_names = {}
    for nid_s, n in npcs.items():
        nid = int(nid_s)
        npc_names[nid] = n.get("nameId")
        for mid, tid in n.get("dialogMessages") or []:
            msg_owners[int(mid)].append((nid, int(tid)))
        npc_replies[nid] = {int(r): int(t) for r, t in (n.get("dialogReplies") or [])}

    # objectives grouped by step, and the NPC cast of each quest (any objective
    # npc_id or GoToNpc parameter) — used only for the census, to say whether
    # the dialog's owning NPC belongs to the quest it hangs off.
    objs_by_step = defaultdict(list)
    quest_cast = defaultdict(set)
    for o in objectives.values():
        sid = int(o.get("stepId") or 0)
        objs_by_step[sid].append(o)
        qid = int((steps.get(str(sid)) or {}).get("questId") or 0)
        npc_id = o.get("npc_id")
        if npc_id:
            quest_cast[qid].add(int(npc_id))
        if o.get("_type") == "QuestObjectiveGoToNpc":
            params = o.get("parameters") or []
            if params and isinstance(params[0], int):
                quest_cast[qid].add(params[0])

    def resolve_text(tid):
        t = texts.get(tid)
        return t if t else None

    rows = []
    census = defaultdict(int)
    unresolved_owners = []
    for sid_s, s in steps.items():
        sid = int(sid_s)
        did = int(s.get("dialogId") or 0)
        step_objs = objs_by_step.get(sid, [])
        obj_dialogs = [{"objective_id": int(o["id"]), "dialog_id": int(o["dialogId"])}
                       for o in step_objs if int(o.get("dialogId") or 0) > 0]
        if did <= 0 and not obj_dialogs:
            census["steps_without_dialog_signal"] += 1
            continue
        qid = int(s.get("questId") or 0)
        qname = (quests.get(str(qid)) or {}).get("nameId")

        row = {
            "quest_id": qid,
            "quest_name": qname,
            "step_id": sid,
            "step_name": s.get("nameId"),
            "dialog_id": did if did > 0 else None,
            "objective_dialogs": obj_dialogs,
            "message": None,
            "candidate_replies": [],
            "source": "static",
        }

        if did > 0:
            owners = sorted(msg_owners.get(did, []))
            if not owners:
                census["steps_dialog_id_unresolvable"] += 1
                unresolved_owners.append({"step_id": sid, "dialog_id": did})
            else:
                census["steps_dialog_id_resolved"] += 1
                owner_npcs = sorted({nid for nid, _ in owners})
                text_id = owners[0][1]
                text = resolve_text(text_id)
                # NpcMessages carries a denormalized copy of some message
                # texts; use it only when the text store has nothing.
                if not text:
                    inline = (npc_messages.get(str(did)) or {}).get("messageId")
                    if inline:
                        text = inline
                        census["steps_text_via_npc_messages"] += 1
                if text:
                    census["steps_text_resolved"] += 1
                else:
                    census["steps_text_empty"] += 1
                row["message"] = {
                    "message_id": did,
                    "text_id": text_id,
                    "text": text,
                    "owner_npcs": [{"npc_id": nid, "npc_name": npc_names.get(nid)}
                                   for nid in owner_npcs],
                }
                if len(owner_npcs) > 1:
                    census["steps_multi_owner"] += 1
                # The static reply inventory of every owning NPC: what the
                # server MAY offer at this dialog (visibility is state-driven,
                # this is the candidate set, not the offered set).
                seen = set()
                for nid in owner_npcs:
                    for rid, tid in sorted(npc_replies.get(nid, {}).items()):
                        if rid in seen:
                            continue
                        seen.add(rid)
                        row["candidate_replies"].append(
                            {"reply_id": rid, "text": resolve_text(tid)})
                census["steps_with_candidate_replies"] += 1 if row["candidate_replies"] else 0
                census["candidate_reply_entries"] += len(row["candidate_replies"])
                census["candidate_reply_texts_resolved"] += sum(
                    1 for r in row["candidate_replies"] if r["text"])
                # census: does the owning NPC belong to this quest's cast?
                if set(owner_npcs) & quest_cast.get(qid, set()):
                    census["steps_owner_in_quest_cast"] += 1

        rows.append(row)

    rows.sort(key=lambda r: (r["quest_id"] or 0, r["step_id"] or 0))

    # objective-level census
    obj_pos = [o for o in objectives.values() if int(o.get("dialogId") or 0) > 0]
    census["objectives_total"] = len(objectives)
    census["objectives_with_dialog_id"] = len(obj_pos)
    census["objectives_dialog_resolvable"] = sum(
        1 for o in obj_pos if msg_owners.get(int(o["dialogId"])))
    census["steps_total"] = len(steps)
    census["steps_dialog_id_positive"] = sum(
        1 for s in steps.values() if int(s.get("dialogId") or 0) > 0)
    census["steps_dialog_id_minus_one"] = sum(
        1 for s in steps.values() if int(s.get("dialogId") or 0) < 0)
    census["npcs_total"] = len(npcs)
    census["npcs_with_replies"] = sum(1 for n in npc_replies.values() if n)
    census["npc_reply_entries"] = sum(len(n) for n in npc_replies.values())
    census["npc_reply_texts_resolved"] = sum(
        1 for n in npc_replies.values() for tid in n.values() if resolve_text(tid))

    print("quest_dialog census:")
    for k in sorted(census):
        print(f"  {k}: {census[k]}")
    print(f"  rows_written: {0 if args.dry_run else len(rows)}")
    if unresolved_owners:
        print(f"  unresolved dialogIds ({len(unresolved_owners)}): "
              + json.dumps(unresolved_owners[:10]))

    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(args.out)
        print(f"wrote {len(rows)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())