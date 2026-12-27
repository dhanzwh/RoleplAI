# RoleplAI Agent Instructions — v4.9 Campaign Mode & Universal Roleplay

Read this file before changing the memory integration or the roleplay turn pipeline.

## Canonical implementation

- The reusable engine source of truth is https://github.com/dhanzwh/roleplay-memory-engine.
- The application vendors canonical engine modules under src/lib/memoryV4/.
- Keep vendor modules byte-identical to the matching canonical files unless an app-specific adapter is required and explicitly documented.
- Read docs/roleplay-memory-v4/V4.9_ROLEPLAY_MODE.md for campaign genre/purpose detection, mode-switch behavior, and v6 persistence.
- Read docs/roleplay-memory-v4/V4.7_WORLD_NPC_EVOLUTION.md for host API and persistence contracts.
- Read docs/roleplay-memory-v4/V4.6_NPC_IDENTITY.md for profile and relationship continuity.
- Do not create duplicate location registries, scene-presence systems, episodic stores, character mind stores, profile registries, or relationship graphs.

## Required turn context

For each generated roleplay turn, build memory context through the existing MemoryV4HostManager path.

1. Pass the authoritative fictional story date/time through storyTimeAnchor. Never use Date.now(), message createdAt, database timestamps, or the real current date as fictional story time.
2. Pass activeSpeakerIds for the characters whose stable personality/voice/relationship context is needed.
3. Pass perspectiveCharacterIds separately for characters whose private memory and knowledge permissions are being checked. A character being the speaker does not automatically grant it access to every private event.
4. Pass activeWorldEntityIds for important ongoing projects, organizations, places, assets, investigations, or long-running situations that must stay visible even when not named in the latest message.
5. Keep includeWorldEvolution enabled for normal roleplay. Include planned changes only when the prompt is explicitly about plans or future possibilities.

## World and continuity tracking

At every completed user turn and relevant scene transition, inspect whether source material explicitly introduces, changes, ends, or plans a durable entity or state.

Track durable entities such as:
- Characters and organizations.
- Projects, construction sites, businesses, facilities, and assets.
- Canonical places whose physical, operational, ownership, occupancy, safety, or condition can change.
- Long-running situations, investigations, negotiations, conflicts, crises, agreements, and story arcs.
- Long-running scenes only when they have an identity/state beyond the active turn.

Reuse stable IDs. For a place already present in GeographicIdentityRegistry, reuse that exact location ID. RoleplayMemoryEngine mirrors known canonical locations into the temporal world entity registry; do not register a parallel name-based place identity.

Use the existing systems for their original jobs:
- GeographicIdentityRegistry: canonical geographic identity and hierarchy.
- NarrativeContinuityEngine: current scene, character presence, activity, intentions, travel, departure, and arrival.
- EpisodicMemoryStore: a distinct visit, meeting, trip, milestone, or other completed occurrence.
- TemporalWorldStateEngine: durable entities and changing facts over fictional time.
- characterMind.ts: moment-to-moment subjective beliefs, goals, feelings, suspicions, and intentions.
- NpcProfileRegistry: stable personality and sustained behavioral development.
- SocialRelationshipGraph: explicit directed relationships and their time-valid history.

Do not copy every scene visit into a separate world entity. A hotel is one place; each visit is its own episode. A current arrival belongs in narrative continuity. A long-running construction site may be a durable place entity plus a project entity, each with its own state facts.

### Recording facts

Create a world entity only when it has ongoing identity/state value. Use the API:

- POST /api/memory-v4/:sessionId/world/entities
- POST /api/memory-v4/:sessionId/world/entities/:entityId/review

For a newly described entity, use candidate review state unless the host is processing explicit, unambiguous user canon or an already-reviewed canonical source. Do not accept model speculation automatically.

Store property changes as facts, not repeated entity overwrites:
- POST /api/memory-v4/:sessionId/world/facts
- GET /api/memory-v4/:sessionId/world/facts
- POST /api/memory-v4/:sessionId/world/facts/:factId/review
- POST /api/memory-v4/:sessionId/world/facts/:factId/activate
- POST /api/memory-v4/:sessionId/world/facts/:factId/supersede

Use stable predicate names such as PHASE, STATUS, OWNER, LOCATION, CONDITION, CAPACITY, STAFFING, OCCUPANCY, and other precise campaign-specific fields.

Every accepted fact must have:
- A stable fact ID and subject entity ID.
- A source reference to the exact user turn, lorebook passage, or completed event supporting it.
- A fictional validFrom timestamp; validTo only when the fact stops being true.
- A confidence and evidence/assertion class appropriate to the source.
- A review decision consistent with the source.

Plans are not completed facts. If a character says construction is planned, use mode=planned. If the source explicitly says the foundation has been completed and structural work begins, supersede the foundation phase at that exact fictional time. Do not infer construction progress merely because months pass or because it is a plausible next phase.

When a current fact changes, retain the earlier fact as historical. Use plan activation or fact supersession. Never silently delete or overwrite an earlier state. Query as-of the active fictional timestamp to determine which state was true in a past scene.

### Character age

- Store date of birth only when the source provides it.
- If only a numeric age is given, store an ageAnchor with the exact fictional date on which that age was stated.
- Add birthdayMonthDay only when the birthday is explicitly sourced.
- If the birthday is unknown, preserve uncertainty and do not claim an exact age increase. Ask the roleplay owner to establish a birthday only when exact age progression materially matters.
- Age calculations always use the active story date, not the computer clock.

## NPC personality and relationships

Propose sustained character development only when a meaningful behavioral change is supported by a linked experience/event. A temporary mood, one angry reaction, or one unusually kind action is not by itself a permanent trait change.

Use:
- POST /api/memory-v4/:sessionId/npc-evolutions
- GET /api/memory-v4/:sessionId/npc-evolutions?characterId=...
- POST /api/memory-v4/:sessionId/npc-evolutions/:evolutionId/review

Every evolution should include the character ID, field, operation (add/remove/replace), values, source event IDs, fictional effective time, confidence, and review status. New proposals default to candidate and do not affect prompt identity until accepted.

For a relationship change:
- Register an explicit directed edge using POST /api/memory-v4/:sessionId/npc-relationships with validFrom set to the fictional start.
- End it using POST /api/memory-v4/:sessionId/npc-relationships/:edgeId/end with effectiveAt and a source.
- Preserve the ended edge in history.
- Do not invent inverse edges. Do not infer biological/adoptive kinship from honorifics, titles, surnames, proximity, or familiar speech.

Stable profile evolution is not a replacement for scene-level mental state. Use characterMind.ts for temporary emotions, beliefs, plans, and subjective conclusions.

## NPC knowledge provenance

Before using private facts in a character's generation context, check what that exact character knows at the active fictional time.

Use explicit APIs:
- POST /api/memory-v4/:sessionId/npc-knowledge/characters
- POST /api/memory-v4/:sessionId/npc-knowledge/events (requires a fictional timestamp and explicit participants/witnesses)
- POST /api/memory-v4/:sessionId/npc-knowledge/utterance (requires a fictional timestamp and exact heardBy IDs)\n- POST /api/memory-v4/:sessionId/npc-knowledge/witness
- POST /api/memory-v4/:sessionId/npc-knowledge/telling (requires a separately registered viaEventId conversation/utterance event with its fictional story timestamp)
- POST /api/memory-v4/:sessionId/npc-knowledge/report (requires a fictional timestamp)
- POST /api/memory-v4/:sessionId/npc-knowledge/rumor (requires a fictional timestamp)
- POST /api/memory-v4/:sessionId/npc-knowledge/inference (requires a fictional timestamp)
- GET /api/memory-v4/:sessionId/npc-knowledge/:characterId?asOf=...

Knowledge distinctions:
- Witnessed: direct observation of the specific registered event/fact, within the event's actual scope.
- Told/reported: the receiving character knows that a source conveyed information; it remains attributed testimony, not automatically verified truth.
- Rumor: unverified claim only. Never convert it into objective world canon.
- Inference: a character's own conclusion from information already known to that character. It is not an objective fact.
- Read/public/manual: use only when the source and access conditions explicitly support it.

A report must not be sent by a character who does not already know the information. An inference must cite knowledge IDs already known to the character. Scene presence, family ties, employment, relationship status, name mentions, or shared location alone never grant knowledge. For a historical telling, first register the actual conversation using npc-knowledge/utterance with the exact speakerId, heardBy IDs, text, and fictional timestamp. Then pass its returned event ID as viaEventId to npc-knowledge/telling. Never substitute the source event's original date for a later telling date. Historical retrieval fails closed for private grants whose source event or time is missing.

## Snapshot and source safety

- Use MemoryV4HostManager for mutations so snapshots persist through the app's existing path.
- Campaign snapshots are v5. The manager creates pre-migration backups when loading older v1-v4 saves.
- Do not rewrite, normalize, reformat, delete, or split the original lorebook.
- Store derived entities, facts, reviews, knowledge grants, and event records only in the session's derived snapshot/sidecar storage.
- Never commit private campaign data, private conversations, credentials, or original lorebook contents.

## Completion checklist

Before claiming a change is finished:
1. Run app TypeScript lint/type-check.
2. Run the production build.
3. Run engine audit, type-check, build, and regression tests if canonical modules changed.
4. Compare canonical module content hashes with the app vendor copies.
5. Check the exact GitHub Actions run for both repositories.
6. Report any feature that is API-ready but not yet wired into the live turn-extraction flow or seeded into the active campaign.


## Campaign genre and purpose (v4.9)

Before generation, resolve the current campaign presentation mode through memoryV4Manager.resolveRoleplayMode(sessionId, latestUserMsg, campaignContext).

- Keep the active genre/purpose unless the latest user turn explicitly requests a new roleplay/campaign mode.
- Do not switch because an in-world message mentions a dragon, sword, office, CEO, spaceship, or other genre vocabulary.
- Inject the returned presentation prompt into the generation system prompt regardless of whether memory-v4 retrieval is in shadow mode.
- Use the session API to explicitly inspect/set/clear a profile when the UI provides a mode control.
- Preserve system prompt, lorebook, established format, and canon. Do not fabricate mechanics or outcomes.
- Snapshot v6 is canonical. Preserve and back up v1-v5 saves before migration; never assign a mode to an old save by guess.
- The mode is session-scoped. Until memory partitioning exists, use separate app sessions for unrelated campaigns.
