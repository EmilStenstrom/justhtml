// Display serialized output literally, including when sanitization is disabled.
function token(kind, text) {
	const span = document.createElement("span");
	span.className = `tok-${kind}`;
	span.textContent = text;
	return span;
}

function highlightHtml(out, source) {
	for (const part of source.split(/(<[^>]+>)/g)) {
		if (!part.startsWith("<") || !part.endsWith(">")) {
			if (part) out.append(part);
			continue;
		}
		if (part.startsWith("<!")) {
			out.append(token(part.startsWith("<!--") ? "comment" : "punct", part));
			continue;
		}

		// Tokenization only affects colors. Preserve every character verbatim.
		const opening = part.startsWith("</") ? "</" : "<";
		out.append(token("punct", opening));
		const inner = part.slice(opening.length, -1);
		let first = true;
		for (const [value] of inner.matchAll(/\s+|"[^"]*"|'[^']*'|[^\s"'=/]+|./g)) {
			if (/^\s/.test(value)) {
				out.append(value);
			} else if (value === "=" || value === "/") {
				out.append(token("punct", value));
			} else if (value.startsWith('"') || value.startsWith("'")) {
				out.append(token("string", value));
			} else {
				out.append(token(first ? "tag" : "attr", value));
				first = false;
			}
		}
		out.append(token("punct", ">"));
	}
}

function highlightMarkdown(out, source) {
	for (const [index, line] of source.split("\n").entries()) {
		if (index) out.append("\n");
		if (/^#{1,6}\s/.test(line)) {
			out.append(token("md-heading", line));
			continue;
		}
		let offset = 0;
		for (const match of line.matchAll(/`[^`]+`|\]\(([^)]+)\)/g)) {
			const [value, url] = match;
			out.append(line.slice(offset, match.index));
			if (url) {
				out.append("](", token("md-link", url), ")");
			} else {
				out.append(token("md-code", value));
			}
			offset = match.index + value.length;
		}
		out.append(line.slice(offset));
	}
}

window.setOutput = function setOutput(text, format, ok) {
	const output = document.getElementById("outputCode");
	const fragment = document.createDocumentFragment();
	if (ok && format === "html") {
		highlightHtml(fragment, text);
	} else if (ok && format === "markdown") {
		highlightMarkdown(fragment, text);
	} else {
		fragment.textContent = text;
	}
	output.replaceChildren(fragment);
};

window.setErrors = function setErrors(errors) {
	const el = document.getElementById("errors");
	if (!el) return;

	el.replaceChildren();

	if (!errors || errors.length === 0) {
		const empty = document.createElement("div");
		empty.className = "error-empty";
		empty.textContent = "No errors detected.";
		el.appendChild(empty);
		return;
	}

	for (const err of errors) {
		const row = document.createElement("div");
		row.className = "error-row";

		const loc = document.createElement("div");
		loc.className = "error-loc";
		const l = err.line !== null ? err.line : "?";
		const c = err.column !== null ? err.column : "?";
		loc.textContent = `${l}:${c}`;

		const cat = document.createElement("div");
		cat.className = `error-cat cat-${err.category}`;
		cat.textContent = err.category;

		const msg = document.createElement("div");
		msg.className = "error-msg";
		msg.textContent = err.message;

		row.appendChild(loc);
		row.appendChild(cat);
		row.appendChild(msg);
		el.appendChild(row);
	}
};
