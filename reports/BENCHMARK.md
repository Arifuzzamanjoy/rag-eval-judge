# Benchmark results

Generated 2026-12-08 20:29 UTC on `motor-policy-booklet.pdf` (156 chunks). Answer/judge mode: **local only (no LLM)**.

> LLM was configured but unavailable: LLM unavailable: this key has no access to the requested model ({"error":{"message":"The requested model is not available for your application.","type":"permission_error","param":null,"code":"permission_denied"}})

## 1. Does search find the right page?

Share of questions where a passage from the correct page is ranked first (Hit@1), in the top 3 / top 5, and Mean Reciprocal Rank.

| System | Hit@1 | Hit@3 | Hit@5 | MRR@5 | ms/query |
|---|---|---|---|---|---|
| Keyword search (BM25) | 78.8% | 94.2% | 98.1% | 0.868 | 0 |
| Embedding search (bge-small) | 88.5% | 98.1% | 98.1% | 0.929 | 285 |
| Hybrid (BM25 + embeddings, RRF) | 88.5% | 98.1% | 98.1% | 0.933 | 22 |
| Hybrid + cross-encoder re-rank | 94.2% | 100.0% | 100.0% | 0.968 | 1212 |

## 2. Are the answers right?

52 hand-checked questions with known answers, plus 5 questions the document can't answer.

| Metric | Result | What it means |
|---|---|---|
| Answer accuracy | **82.7%** | Answer contains every required fact (amounts, days, numbers) |
| Correctness (NLI) | 58.5% | How fully the answer implies the reference answer |
| Faithfulness | 100.0% | Share of answer statements backed by the retrieved text |
| Fully grounded answers | 100.0% | Answers where every statement is backed |
| Cites the right page | 94.2% | At least one citation is on the gold page |
| Out-of-scope refused | 40.0% | Said "not in the document" instead of guessing |
| Wrongly refused | 0.0% | Refused a question the document does answer |
| Latency p50 / p95 | 8389 / 15585 ms | Search + answer + check, CPU |

Accuracy by topic: automated cars 100.0%, claims 66.7%, contacts 66.7%, contract 100.0%, courtesy car 100.0%, driving abroad 100.0%, electric cars 100.0%, exclusions 100.0%, glossary 100.0%, hire car 100.0%, keys 50.0%, legal cover 50.0%, liability 100.0%, misfuelling 100.0%, new car replacement 66.7%, no claim discount 100.0%, personal accident 0.0%, personal belongings 0.0%, personal benefits 0.0%, repairs 100.0%, theft 100.0%, vandalism 100.0%, windscreen 100.0%

<details><summary>Questions missed</summary>

- **q01** How much will the insurer pay if my car is damaged?  
  → If we're dealing with your claim under sections 2 or 4 of your policy and the loss or damage happens outside the territorial limits, we'll either: repay your travel costs up to £50 per day, up to a total of £500 per clai
- **q09** What injuries does personal accident cover pay out for, and how soon must they happen?  
  → If you or your partner are accidentally injured while travelling in or getting in or out of your car, we'll pay you or your legal representatives up to the amounts shown in 'What your cover includes' on page 8. [1] If we
- **q12** When will my damaged new car be replaced rather than repaired?  
  → Replace – we'll replace whatever is lost or damaged if that's more cost-effective than repairing. [2] Your car will not qualify for repair under our 5-year Guarantee if the cause is a lack of maintenance, wear and tear, 
- **q13** Which personal belongings are not covered?  
  → We do not cover speed assessment detection devices or any personal portable electronic or entertainment equipment (this may be covered under the Personal Belongings cover in Section 6 of this policy). [2] But not any per
- **q23** What is the overall limit for Motor Legal Cover claims about the same incident?  
  → Overall limit for all claims, including appeals or counterclaims, to do with the same incident [1] The amount shown includes any VAT payable, and is the most we'll pay for all claims, including any appeal or counterclaim
- **q25** What number do I call to make a claim?  
  → Windscreen claims 0800 328 9150 [1] If you have Essentials, Comprehensive or Comprehensive Plus cover Motor legal helpline 0345 246 2408 If you have Motor Legal Cover Help with anything else 0345 877 6680 Store these num
- **q28** What does 'reasonable chance of succeeding' mean for Motor Legal Cover?  
  → Reasonable chance of succeeding [1] Checking whether your claim has a reasonable chance of succeeding Before we go ahead, we must agree with your appointed representative that your claim has a reasonable chance of succee
- **q33** What do I need to do if my car keys are stolen?  
  → If your keys are stolen, you'll need to pay the theft excess. [1] While driving your car abroad, we'll cover your car keys if they are stolen when: You have Comprehensive cover and you've added Foreign Use Extension to y
- **q48** What do I need to provide for the Uninsured Driver Promise?  
  → If you claim for an accident that isn't your fault, and the driver of the vehicle that hits your car is uninsured, the No Claim Discount on this policy will not be affected and you will not need to pay an excess. [1] Onc

</details>

## 3. Can the judge be trusted?

52 answers labelled by hand against their source text: 24 faithful, 28 containing a hallucination (wrong number, flipped meaning, wrong entity, or an invented extra detail). Each judge must tell them apart.

| Judge | Balanced acc. | Hallucinations caught | Precision | F1 | Cohen's κ |
|---|---|---|---|---|---|
| Word-overlap baseline | **78.0%** | 89.3% | 75.8% | 0.820 | 0.568 |
| NLI, whole answer (no claim split) | **88.4%** | 89.3% | 89.3% | 0.893 | 0.768 |
| NLI, claim-level (offline judge) | **88.4%** | 89.3% | 89.3% | 0.893 | 0.768 |

Hallucinations caught, by type:

| Judge | attribute swap | contradiction | entity | negation | number | scope | subtle wording | unsupported addition |
|---|---|---|---|---|---|---|---|---|
| Word-overlap baseline | 0.0% | 100.0% | 75.0% | 100.0% | 87.5% | 100.0% | 100.0% | 100.0% |
| NLI, whole answer (no claim split) | 100.0% | 85.7% | 100.0% | 100.0% | 87.5% | 100.0% | 0.0% | 100.0% |
| NLI, claim-level (offline judge) | 100.0% | 85.7% | 100.0% | 100.0% | 87.5% | 100.0% | 0.0% | 100.0% |

_Total benchmark runtime: 705.1 s._
