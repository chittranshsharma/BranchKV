"""Built-in examples. Text is data and no model output is executed."""

from pathlib import Path

TASKS = [
    ("explain", "Explain", "Explain Window.push and the exact boundary rule in one paragraph."),
    ("optimize", "Optimize", "Improve counts() for frequent queries. Show the changed Python code."),
    ("tests", "Write tests", "Write two more pytest tests for Window. Include empty input."),
    ("review", "Review", "Review this implementation for bugs. Give one concrete failing example."),
    ("docs", "Document", "Write a short README example for this module."),
    ("refactor", "Refactor", "Refactor Window for readability. Preserve its public interface."),
    ("edge", "Find edge cases", "List edge cases for unordered timestamps and invalid windows."),
    ("types", "Add types", "Add Python type annotations to the Window class."),
]
PRESETS = ("Shared prefix", "Copy on write", "Memory pressure", "Bad prediction", "Independent vs shared")


def root_ids(model, n):
    if not 1 <= n <= 8192:
        raise ValueError("Choose a repository length between 1 and 8192 tokens")
    base = Path(__file__).parent / "example"
    repo = "Repository: event-window\n" + "".join(
        f"\n# {name}\n" + (base / name).read_text(encoding="utf8") for name in ("window.py", "test_window.py")
    )
    # Deterministic event log makes the requested token window reproducible.
    data = "\n# events.csv\ntime,kind\n" + "".join(
        f"{i},{'join' if i % 3 else 'leave'}\n" for i in range(3000)
    )
    text = repo + data
    if model.tokenizer is not None:
        text = model.tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": "You are a precise Python reviewer. Work only with the repository provided.",
                },
                {"role": "user", "content": text + "__TASK__"},
            ],
            tokenize=False,
        ).split("__TASK__")[0]
    return model.encode(text)[:n]


def instruction(model, prefix, text):
    if model.tokenizer is None:
        return model.encode("\nTask: " + text)
    template = model.tokenizer.apply_chat_template(
        [{"role": "user", "content": "__PREFIX__\nTask: " + text}], tokenize=False, add_generation_prompt=True
    )
    ending = template.split("__PREFIX__", 1)[1]
    bound = model.tokenizer.decode(prefix, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    full = model.encode(bound + ending)
    if full[: len(prefix)] != prefix:
        # A punctuation/whitespace merge may change the last ID. Try a plain word boundary.
        full = model.encode(bound + "Task: " + ending.split("Task: ", 1)[1])
    if full[: len(prefix)] != prefix:
        raise ValueError("Task changes the tokenized prefix. Choose a different root length.")
    return full[len(prefix) :]


def unique(e, base):
    if e.name_available(base):
        return base
    return next(f"{base}-{i}" for i in range(2, 131) if e.name_available(f"{base}-{i}"))


def fanout(e, parent, count):
    tasks = [
        (unique(e, name), label, instruction(e.model, e.branches[parent].ids, text))
        for name, label, text in TASKS[:count]
    ]
    return e.fork_tasks(parent, tasks)


def initial(e, n=2048, count=4):
    e.prefill("root", root_ids(e.model, n))
    fanout(e, "root", count)


def preset(e, name):
    if name not in PRESETS:
        raise ValueError("Unknown preset")
    if name == "Shared prefix":
        initial(e, 2048, 8)
    elif name == "Copy on write":
        e.prefill("root", root_ids(e.model, 31))
        e.checkpoint("root", "saved")
        for child in ("left", "right"):
            e.fork("saved", child, child.title() + " edit")
        for child, letter in (("left", "L"), ("right", "R")):
            e.append(child, e.model.encode(letter))
    elif name in ("Memory pressure", "Bad prediction"):
        bad = name == "Bad prediction"
        e.policy = "hint" if bad else "lru"
        e.set_quota(min(32, e.capacity))
        for i, key in enumerate(("alpha", "beta", "gamma")):
            e.prefill(key, e.model.encode(key)[0:1] + root_ids(e.model, 254), f"Workspace {i + 1}")
            if i == 0:
                e.pause(key)
                if bad:
                    e.hint(key, 0, 8)
        target = "beta" if bad else "alpha"
        e.resume(target)
        e.append(target, e.model.encode("!"))
    else:
        prefix = root_ids(e.model, 512)
        for i in range(4):
            e.prefill(f"task{i}", prefix, "Independent")
        e.emit("metrics", "Four independent copies")
        for i in range(1, 4):
            e.release(f"task{i}")
        for i in range(1, 4):
            e.fork("task0", f"task{i}", "Shared")
    e.emit("metrics", name + " complete")
