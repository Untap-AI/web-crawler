"""Score how often a company's bot would find the answer to a customer's question."""

import json
import random
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI
from upstash_vector import Index

MODEL = "gpt-6-luna"
QUESTION_COUNT = 20
# The chatbot also sends its ten best matches.
RESULTS_PER_QUESTION = 10


def ask(client, prompt, properties):
    response = client.responses.create(
        model=MODEL,
        input=prompt,
        reasoning={"effort": "none"},
        text={
            "format": {
                "type": "json_schema",
                "name": "answer",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                },
            }
        },
    )

    return json.loads(response.output_text)


def write_question(client, text):
    return ask(
        client,
        "Write one question a real prospective customer would type into this company's website chat, "
        "in their own words, whose short specific answer is stated in the text. Set usable to false "
        f"if the text has no fact a customer would ask about.\n\n{text}",
        {"question": {"type": "string"}, "answer": {"type": "string"}, "usable": {"type": "boolean"}},
    )


def is_answered(client, question, passages):
    result = ask(
        client,
        f"Question: {question['question']}\nCorrect answer: {question['answer']}\n\n"
        "Do the passages below contain the correct answer (same facts, any wording)?\n\n"
        + "\n---\n".join(passages),
        {"answered": {"type": "boolean"}},
    )

    return result["answered"]


def score_company(environment, chunks):
    """Return (answered, asked, missed questions)."""
    client = OpenAI(api_key=environment["OPENAI_API_KEY"])
    index = Index(
        url=environment["UPSTASH_VECTOR_REST_URL"], token=environment["UPSTASH_VECTOR_REST_TOKEN"]
    )
    sample = random.sample(chunks, min(QUESTION_COUNT, len(chunks)))

    def check(chunk):
        question = write_question(client, chunk["text"])

        if not question["usable"]:
            return None

        matches = index.query(
            data=question["question"],
            top_k=RESULTS_PER_QUESTION,
            include_data=True,
            namespace=environment["UPSTASH_NAMESPACE"],
        )
        passages = [match.data for match in matches if match.data]

        return question["question"], is_answered(client, question, passages)

    with ThreadPoolExecutor(5) as pool:
        results = [result for result in pool.map(check, sample) if result is not None]

    missed = [question for question, answered in results if not answered]

    return len(results) - len(missed), len(results), missed
