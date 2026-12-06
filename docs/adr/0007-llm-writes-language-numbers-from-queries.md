# ADR-0007: LLM writes language only; all numbers come from queries

- Status: proposed (decide at R5)
- Date: 2026-12-06

## Context
The vision requires recommendations backed by observations, "not generic AI-generated basketball advice".
Language models can state numbers or patterns that the data does not support.

## Decision (proposed)
Insights are found and tested by deterministic statistical code over the store. An LLM (Claude API) only
turns verified findings into readable text and answers questions by calling read-only query tools. A
verifier checks every number and claim in the output against the evidence before anything is shown.

## Consequences
Slower to build than a free-form chatbot. Every statement is traceable (NFR-EXP-01/02), and "not enough
data" becomes a normal answer.
