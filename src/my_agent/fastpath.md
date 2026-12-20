For small set of fixed(fast path), known questions and varied questions:

Instead of matching keywords, it uses **semantic matching** (embeddings), so different wordings of the same question still hit the fast path. This is better than keyword rules for your 50 fixed questions.

```python
import numpy as np
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

embedder = OpenAIEmbeddings()
llm = ChatOpenAI(model="gpt-4o-mini")

# 1. Your fixed questions mapped to the SQL they run (50 entries in your case)
FIXED = {
    "what is the total sales this month": "SELECT SUM(amount) FROM sales WHERE ...",
    "how many new customers this week":   "SELECT COUNT(*) FROM customers WHERE ...",
    # ... 48 more
}
questions = list(FIXED.keys())
sqls = list(FIXED.values())

# 2. Embed the fixed questions once, at startup
vectors = np.array(embedder.embed_documents(questions))

THRESHOLD = 0.85  # tune this using your own data

def answer(user_question: str, output_format: str) -> str:
    # 3. Find the closest fixed question
    q_vec = np.array(embedder.embed_query(user_question))
    scores = vectors @ q_vec          # cosine similarity (OpenAI vectors are normalized)
    best = int(scores.argmax())

    # 4a. FAST PATH: confident match, so call the tool directly
    if scores[best] >= THRESHOLD:
        result = sql_tool.invoke({"query": sqls[best]})   # adjust to your tool's input
        if not result:
            return "No data found."                        # no model call needed
        return llm.invoke(
            f"Question: {user_question}\nData: {result}\n"
            f"Answer in this format: {output_format}"
        ).content

    # 4b. FALLBACK: no confident match, so let the agent handle it
    out = agent.invoke({"messages": [("user", f"{user_question}\nFormat: {output_format}")]})
    return out["messages"][-1].content
```

## How it works

1. At startup, your 50 questions are converted to vectors once.
2. For each user question, you find the closest fixed question.
3. If the match is strong enough (above the threshold), you run the stored SQL directly. Empty results return "No data found" with zero model cost. Otherwise, one cheap model call formats the data.
4. If the match is weak, the full agent takes over.

## Tips

- **Tune the threshold.** Start at 0.85. Too low means wrong answers on the fast path, and too high means the fast path is rarely used. Test with 20 to 30 real user questions.
- **Log the fallbacks.** Questions that go to the agent often are candidates to add to your fixed list.
- **Add 2 or 3 phrasings per fixed question** to make matching more reliable.
- **Parameters are the catch.** If your fixed questions contain variables (e.g. "sales for _Delhi_ in _March_"), the SQL needs those values. You can either use structured output to extract them with a small model call, or send those questions to the agent.

## Simpler alternative

If you don't want to manage vectors yourself, the [semantic-router](https://github.com/aurelio-labs/semantic-router) library does this matching for you. You define routes with example phrases, and it returns the matching route.
