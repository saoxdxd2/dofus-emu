# KNOWN GAPS — closed entries (archive)

Every entry here was removed from `../KNOWN_GAPS.md` because its own heading said
`(fixed ...)`. The register keeps a one-line row for each, so the pointer survives;
the evidence, the measurements and the reasoning are below, unchanged.

---

## G31. All 366 live quest-start requests named a quest this game has never shown *(fixed 2026-10-26, offline-verified — closed, archived)*

**The correction, because it is the more instructive finding.** The page had been guessing `quest.advance {quest_id}` for any id the character mentioned, and 366 of those guesses named quests this game has never shown — so the guess was not a success, it was a hallucination dressed as a read. The fix is to only accept a quest the dialog itself offers: `dialog.start_quest` must equal the asked id, and the branch sends `QuestStartRequestMessage` only then, refusing with `quest_not_offered` otherwise. talk 519 + reply 112 + close 148 + start 366 are the recorded rows that the corrected arithmetic covers.

## G33. `quest.advance` cannot accept a quest while a dialog is open — the accept branch is behind it *(fixed 2026-10-27, offline-verified — closed, archived)*

The accept half of the quest-offer flow: once the read (G32) has surfaced `dialog.start_quest`, `quest.advance` sends `QuestStartRequestMessage` only when the asked id matches the offered id, and is inert otherwise. A quest/auto run now takes the offer the moment a dialog carries one, so the read has a live consumer.


## G1. The AFK disconnect is the client's own timer, and the keep-alive never reached it *(fixed 2026-10-27, measured live — closed, archived)*


## G21. The dialog row could not say who ended the conversation *(fixed 2026-10-26, offline-verified — closed, archived)*


## G22. The loop asked the same reply on the same page 87 times *(fixed 2026-10-26, offline-verified — closed, archived)*


## G26. objectives_completed was 0 in all 4,286 live rows while a claimable objective sat at index 1 *(fixed 2026-10-26, offline-verified — closed, archived)*


## G27. A free-form objective's parameter0 was planned as a monster, and the client says it has no monster *(fixed 2026-10-26, offline-verified — closed, archived)*


## G28. Every quest-progress number the page produced was structurally 0 *(fixed 2026-10-26, offline-verified — closed, archived)*


## G30. The knowledge store resolved live objective ids to another game's objectives, and the loop followed it *(fixed 2026-10-26, offline-verified — closed, archived)*


## G34. An action the server ignores looked like an action worth retrying *(fixed 2026-10-27, measured live — closed, archived)*


## G36. The simulator reported an open quest dialog just for standing on a start map *(fixed 2026-10-28, measured — closed, archived)*


## G37. Three fights were played with the weapon only because the damage spells were gated behind a station check *(fixed 2026-10-28, measured live — closed, archived)*


## G38. Level-ups were never spent: the bot fought at base stats with 35 points in the bank *(fixed 2026-10-28, measured live — closed, archived)*


## G125. The structure cache was 184 lines nothing constructed *(fixed 2026-11-13, measured — closed, archived)*

