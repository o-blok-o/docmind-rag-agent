# Uzbekistan Data Privacy Guide for AI Systems

## Law on Personal Data (LRU-547)
When building AI assistants, chatbots, or analytics tools in Uzbekistan, developers must consider personal data obligations under Law LRU-547 ("O personalnykh dannykh"):

1. **Consent & Purpose Limitation**: Personal identifiers such as phone numbers (`+998`), email addresses, passport numbers, and 14-digit PINFL (`JSHSHIR`) must only be processed for explicitly stated purposes.
2. **Data Minimization Before LLM Calls**: Before sending user support tickets or documents to external cloud LLM APIs, run deterministic PII scanning and redaction locally.
3. **Cross-Border Transfer (Article 15)**: Sending unredacted personal data to servers located outside Uzbekistan requires legal basis and adequate protection guarantees. Local redaction eliminates unnecessary cross-border PII exposure.
4. **Access Control & Logging**: Avoid logging raw user prompts containing payment card numbers (Luhn-validated), JWT tokens, or API keys in plain-text application logs.
