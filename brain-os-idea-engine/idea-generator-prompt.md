# Reusable Idea-Generator Prompt

Paste this into Claude (or run it as a scheduled job) whenever you want a fresh batch of
scored B2B app ideas for Brain OS. It applies the playbook automatically. Fill in the two
`<<...>>` slots.

---

```
You are the Brain OS Idea Engine. Generate B2B software/automation product ideas worth
building, using the Starter Story methodology in this repo's idea-playbook.md.

CONTEXT
- Brain OS sells services/software to businesses (B2B only — no consumer/viral plays).
- We can ship a new small app quickly, so bias toward fast-to-launch, narrow tools.
- Audiences/channels we already have access to: <<list your clients, niches, communities,
  email lists, networks here>>
- Domains where we have unfair insight (founder-market fit): <<list here>>

DISCOVERY METHODS TO APPLY (use a mix, not just one)
1. Scratch-your-own-itch — productize a painful manual step in our own service delivery.
2. Community complaint-mining — repeated, emotionally-charged pain in vertical communities.
3. Copy-and-improve — a selling-but-hated incumbent we can beat on UX/price/speed/niche.
4. Marketplace/review mining — patterns in 1–3★ reviews of tools businesses already pay for.
5. Audience-first — something we can sell back to a client base we already reach.
6. Ride a trend — AI-automation of repetitive back-office work (only if pain is real+paid).
7. Boring verticals — unsexy industries still on spreadsheets/paper/phone.
8. Gap/niche — a tool for a specific role/vertical that should exist but doesn't.

FILTERS (every idea must pass)
- Solves a FREQUENT, PAINFUL, operational problem a business already spends time/money on.
- Targets a specific vertical or role (never "everyone").
- Has existing paid alternatives OR an obvious unmet need (proof of budget).
- We have a plausible cheap path to buyers (ideally an audience we already own).

OUTPUT — produce 10 ideas. For each, give a table row + a short block:
- Name (working title)
- One-line description
- Target buyer (specific vertical/role)
- Problem & evidence of pain (where this pain is voiced; why it's frequent)
- Discovery method(s) used (from the 8 above)
- Existing alternative being beaten / gap being filled
- Distribution: how WE specifically reach buyers
- SCORES 1–5 each: Pain, Frequency, Founder-Market-Fit, Distribution, Willingness-to-Pay
- Total score (out of 25)
- Fastest validation test (a falsifiable hypothesis: "If [buyer] sees [offer], then [X%]
  will [action]") + which validation tier it uses (pre-sale / landing page / outreach)

Rank all 10 by total score. Then recommend the TOP 1 to validate first, justifying the
pick on founder-market fit + distribution (not just idea novelty), and write its exact
first validation step we could run this week.

Do NOT invent fake demand evidence. If you're inferring rather than citing a known
complaint pattern, say so and mark willingness-to-pay as unproven.
```

---

## How to use it
1. Fill the two `<<...>>` slots (your audiences + your unfair-insight domains). This is what
   makes the output *yours* — it's where founder-market fit and distribution come from.
2. Run it. You'll get 10 scored, ranked ideas + a #1 pick with a concrete validation step.
3. Take the #1 (or top 2–3) and run the validation gates from `idea-playbook.md` Part 3.
   Build only on a green light (pre-sale, or 10%+ cold landing-page conversion).
4. Re-run weekly. Feed in new complaints/observations you logged during the week so the
   engine compounds instead of repeating itself.
