"""MinHash-based reuse of tool output within a single agent run."""

from difflib import unified_diff

from .minhash import LSHIndex, signature, similarity


class ContentReuse:
    """Track full tool outputs so references always point to original text."""

    def __init__(self):
        self.index = LSHIndex()
        self.outputs = []
        self.counts = {}

    def apply(self, call, message):
        """Shorten a read-only tool message in place and report whether it changed."""
        if call["name"] not in ("read_file", "grep", "list_files"):
            return False
        source = ", ".join("%s=%r" % pair for pair in sorted(call["args"].items()))
        output = message["text"]
        message["text"] = self.transform(call["name"], output, source)
        return message["text"] != output

    def transform(self, tool_name, output, path=None):
        """Return a reference and exact line changes when they save space."""
        key = (tool_name, path)
        number = self.counts.get(key, 0) + 1
        self.counts[key] = number
        if len(output) < 160 or output.startswith(("BLOCKED:", "ERROR:")):
            return output

        query = signature(output)
        best = output
        for item_id in sorted(self.index.candidates(query)):
            old_tool, label, old, old_signature = self.outputs[item_id]
            if old_tool != tool_name or similarity(query, old_signature) < 0.70:
                continue
            reference = "[reuse] Use the full output from %s." % label
            if old != output:
                diff = list(unified_diff(old.split("\n"), output.split("\n"), n=0, lineterm=""))
                reference += " Apply these exact line changes:\n" + "\n".join(diff[2:])
            if len(reference) < len(best):
                best = reference

        if len(best) <= len(output) * 0.85:
            return best

        label = "%s(%s) result #%d" % (tool_name, path or "", number)
        self.index.add(len(self.outputs), query)
        self.outputs.append((tool_name, label, output, query))
        return output
