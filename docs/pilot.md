# A pilot for credit research teams

**Buyer:** a head of credit research who reviews analyst spreadsheets before
investment committee meetings. **First task:** check the amount of debt due
beyond five years, its denominator and the resulting share against a supplied
schedule. The sign-off decision stays with the reviewer.

## Why test this workflow?

The [US Bureau of Labor Statistics](https://data.bls.gov/projections/nationalMatrix?ioType=o&queryParams=13-2041)
estimates 64,700 US credit analyst jobs in 2025, including 47,200 in finance
and insurance. These are occupational counts, not buyers or market share.
The initial niche is independent teams with 3-10 analysts who already review
public filings. We have not established how many such teams will pay.

| Alternative | What to compare in a pilot |
|---|---|
| Analyst spreadsheet plus filing | Time to locate both inputs, check units and reconstruct a formula |
| [FactSet document search](https://www.factset.com/tour/ai-enabled-document-search-try-for-free) | Source-linked summaries and comparisons versus checking individual operands |
| Standalone excerpt reader | Lower inference cost and strong accuracy on short excerpts; test whether bounded retrieval saves review time |

## How to reach the first ten teams

Recruit through credit analyst associations and direct outreach to independent
research desks. Ask prospects to demonstrate one recent review using public
documents. Start with three design partners, then seek seven referrals from
analysts and reviewers. No partnerships, commitments or interviews are claimed.

For each team, prepare 20 comparable checks from public excerpts, alternating
the current spreadsheet workflow and an analyst-assisted review. Randomize
which checks use each workflow; do not show the same check twice to a reviewer.
An independent reviewer records completion time, sign, unit and date errors,
abstentions, and corrections to the proposed formula. Count escalations in
elapsed time. The current viewer is a benchmark demo; new cases require
preparation and an ingestion adapter before this pilot can start.

Proceed only if median review time falls by at least 25%, material errors
do not increase, and at least two of the first three teams accept a paid trial.
At a hypothetical loaded labor cost of $75/hour, a $149/month seat needs to
save about two hours a month before integration costs. At 500 consensus
questions per month, estimated model costs alone are about $17.50 per seat.
Neither the price nor the savings have been validated.
