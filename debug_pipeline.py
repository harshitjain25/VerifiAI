"""Quick debug script — run from project root: python debug_pipeline.py"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()

TEST_TEXT = "The WHO was founded on April 7, 1948 and is headquartered in Geneva, Switzerland."

print("=" * 60)
print("STEP 1: Input Processor")
from pipeline.input_processor import process_input
processed = process_input(TEST_TEXT)
print(f"  cleaned_text: {processed.cleaned_text[:80]}")
print(f"  language: {processed.language}, words: {processed.word_count}")

print("\nSTEP 2: Claim Extractor")
from utils.llm_client import get_llm_client
client = get_llm_client()
print(f"  LLM provider: {client.provider}, model: {client.default_model}")

from pipeline.claim_extractor import _load_prompt
prompt_template = _load_prompt()
user_prompt = prompt_template.replace("{{TEXT}}", processed.cleaned_text)
print(f"  Prompt loaded: {len(prompt_template)} chars")

print("  Calling LLM...")
raw = client.json_completion(user_prompt=user_prompt, system_prompt="You are a precise fact-checking assistant. You always respond with valid JSON only.")
print(f"  LLM raw response: {raw}")

from pipeline.claim_extractor import extract_claims
claims = extract_claims(processed)
print(f"  Claims extracted: {len(claims)}")
for c in claims:
    print(f"    - [{c.importance.value}] ({c.claim_type.value}) {c.claim_text}")

if not claims:
    print("\n  !! PROBLEM: No claims extracted. Pipeline will return 50%.")
    sys.exit(1)

print("\nSTEP 3: Query Builder")
from pipeline.query_builder import build_queries
cwq = build_queries(claims)
for c in cwq:
    print(f"  Claim: {c.claim_text[:50]}")
    print(f"  Queries: {c.queries}")

print("\nSTEP 4: Retriever")
from pipeline.retriever import retrieve_evidence
cwe = retrieve_evidence(cwq)
for c in cwe:
    print(f"  Claim: {c.claim_text[:50]}")
    print(f"  Evidence chunks: {len(c.raw_chunks)}")
    for chunk in c.raw_chunks[:2]:
        print(f"    [{chunk.source_name}] score={chunk.hybrid_score:.3f} | {chunk.text[:80]}")

print("\nSTEP 5: Evidence Selector")
from pipeline.evidence_selector import select_evidence
cwe = select_evidence(cwe)
for c in cwe:
    print(f"  Claim: {c.claim_text[:50]} → {len(c.raw_chunks)} chunks kept")

print("\nSTEP 6: Verifier (manual call to see raw LLM output)")
from pipeline.verifier import _build_evidence_block, _max_embed_similarity, _load_prompt as load_verifier_prompt
from pathlib import Path

verifier_prompt_template = load_verifier_prompt()

for cwe_item in cwe:
    print(f"\n  Claim: {cwe_item.claim_text}")
    print(f"  Evidence chunks available: {len(cwe_item.raw_chunks)}")

    if not cwe_item.raw_chunks:
        print("  !! NO EVIDENCE — will return NOT_ENOUGH_INFO")
        continue

    # Show embed similarity
    embed_sim = _max_embed_similarity(cwe_item.claim_text, cwe_item.raw_chunks)
    print(f"  Max embed similarity: {embed_sim}")

    # Show evidence block sent to LLM
    evidence_block = _build_evidence_block(cwe_item.raw_chunks)
    print(f"  Evidence block ({len(evidence_block)} chars):")
    print("  ---")
    print("  " + evidence_block[:600].replace("\n", "\n  "))
    print("  ---")

    # Call LLM directly and show raw response
    user_prompt = verifier_prompt_template.replace("{{CLAIM}}", cwe_item.claim_text).replace("{{EVIDENCE}}", evidence_block)
    print("  Calling verifier LLM...")
    raw_verdict = client.json_completion(user_prompt=user_prompt,
        system_prompt="You are a rigorous fact-checking assistant. You always respond with valid JSON only.")
    print(f"  Raw LLM verdict: {raw_verdict}")

from pipeline.verifier import verify_claims
results = verify_claims(cwe)
for r in results:
    print(f"\n  FINAL [{r.verdict.value}] conf={r.confidence:.0%} | {r.claim_text[:50]}")
    print(f"    Explanation: {r.explanation[:150]}")
    for cit in r.citations:
        print(f"    Citation: {cit.source_name} — {cit.url}")

print("\nSTEP 8: Scorer")
from pipeline.scorer import compute_credibility_score
score = compute_credibility_score(results)
print(f"  Score: {score.normalized_score}/100 ({score.label.value})")
print(f"  Breakdown: supports={score.breakdown.supports_count} refutes={score.breakdown.refutes_count} nei={score.breakdown.not_enough_info_count}")

print("\n" + "=" * 60)
print("DEBUG COMPLETE")
