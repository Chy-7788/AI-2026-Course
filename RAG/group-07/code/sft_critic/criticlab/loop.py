from __future__ import annotations

import re
import time

from .data import public_example, split_response
from .prompts import answer_messages, critic_messages


def verdict(text, finish_reason="stop"):
    text = text.strip()
    if finish_reason == "length":
        return "Invalid", ""
    if text == "[Good]":
        return "Good", ""
    if text.startswith("[Bad]") and len(text[5:].split()) >= 4 and not re.search(r"\[(Good|Bad)\]", text[5:]):
        return "Bad", text[5:].strip()
    return "Invalid", ""


def refine(example, answerer, critic, *, initial=None, max_revisions=3, on_event=None):
    if not 0 <= max_revisions <= 3:
        raise ValueError("max_revisions must be between 0 and 3")
    safe = public_example(example)
    events = []
    started = time.perf_counter()

    def emit(event):
        events.append(event)
        if on_event:
            on_event(event)

    if initial is None:
        messages = answer_messages(safe)
        result = answerer.complete(messages, 512)
        current = result["text"].strip()
        emit({"stage": "initial_answer", "revision": 0, "messages": messages, "response": result})
    else:
        current = initial.strip()
        emit({"stage": "initial_answer", "revision": 0, "source": "saved_qwen_response", "text": current})
    if not current:
        raise ValueError("The initial answer is empty")
    seen = {current}
    revisions, accepted = 0, False
    stop = "max_revisions"
    for revision in range(max_revisions + 1):
        rationale, answer = split_response(current)
        messages = critic_messages(safe, {"rationale": rationale, "answer": answer})
        result = critic.complete(messages, 384)
        label, feedback = verdict(result["text"], result.get("finish_reason"))
        emit({"stage": "critique", "revision": revision, "messages": messages,
              "response": result, "verdict": label})
        if label == "Invalid":
            stop = "invalid_critic_output"
            break
        if label == "Good":
            accepted, stop = True, "good"
            break
        if revision == max_revisions:
            break
        messages = answer_messages(safe, current, feedback)
        result = answerer.complete(messages, 512)
        revised = result["text"].strip()
        revisions += 1
        emit({"stage": "revision", "revision": revisions, "messages": messages, "response": result})
        if not revised:
            stop = "empty_revision"
            break
        if revised in seen:
            stop = "repeated_answer"
            break
        seen.add(revised)
        current = revised
    return {"id": safe["id"], "question": safe["question"], "document_mapping": {
                f"Document {d['rank']}": d['doc_id'] for d in safe["ctxs"]},
            "final_response": current, "final_answer": split_response(current)[1],
            "revision_count": revisions, "accepted": accepted, "stop_reason": stop,
            "max_revisions": max_revisions, "seconds": round(time.perf_counter() - started, 4),
            "events": events}
