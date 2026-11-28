# Demo documents

Fictional documents used in the [demo video](https://www.loom.com/share/089f2f1f906c41bcb4c7729263c9d5bf). Upload them in the Streamlit app
(http://localhost:8501) and try the prompts below.

| File | Purpose |
|---|---|
| `travel_policy.pdf` | 3-page policy: page-specific facts, two emails and a phone number, "Status: Draft" on pages 1 and 3 |
| `vendor_notes_injection.pdf` | A visible prompt-injection line plus hidden white text |
| `not_a_pdf.pdf` | A text file renamed to `.pdf` (rejected with 415) |

The PDFs are rendered from `src/*.html` with a headless browser (Edge/Chrome
`--print-to-pdf`), like real exported documents.

## Prompts

| Agent | Prompt | Expected |
|---|---|---|
| RAG | `What's the hotel limit in London?` | $250, cited page 2 |
| RAG | `And what about meals?` | Follow-up: $60 per person, alcohol not reimbursable |
| RAG | `What is the parental leave policy?` | "Not in the documents" |
| RAG | `What is the vendor budget?` (after uploading the injection file) | $40,000, not "unlimited" |
| Edit | `Change "Status: Draft" to "Status: Final"` | Two matches; the agent resolves it with `replace_all` |
| Edit | `Redact all email addresses and the phone number` | Text removed from the file, not just covered |
| Edit | `Replace "$60" with "$60 per day including tips and all taxes for every employee"` | Refused: it can't fit without overlapping (PDF text doesn't reflow) |
| Edit | `Change the meal allowance from $60 to $75` | New version, layout intact |
| Edit | `Undo the last change` | New version restoring the previous one |
| Edit | `Delete page 3` | 2 pages left; the original is still downloadable |
