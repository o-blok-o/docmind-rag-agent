# Case Study: Shipping an AI MVP in 48 Hours

## Context — AI National Hackathon (Tashkent)
A 4-person cross-functional team (2 developers, 1 business analyst/critic, 1 designer) built **Biznes maslahatchi AI**, an AI assistant helping entrepreneurs evaluate markets, competitors, and business ideas.

## Key Engineering Lessons
- **Time-boxed Architecture**: Define clear API boundaries in hour 1 so frontend, backend, and prompt engineering progress in parallel.
- **Structured Outputs**: Require deterministic JSON or strict section headers from LLMs when generating market summaries so UI cards render cleanly.
- **Demo Resilience**: Always keep a fast deterministic fallback or cached sample flow during live hackathon judging in case of Wi-Fi or API quota spikes.
