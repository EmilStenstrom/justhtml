/* global loadPyodide, setOutput, setErrors */

const STATUS = {
	INIT: "Loading Pyodide…",
	INSTALL: "Installing justhtml…",
	READY: "Ready.",
	RUNNING: "Running…",
};

let pyodide;
let renderFn;
let scheduledRun = null;
let uiEnabled = true;

function isGitHubPages() {
	const host = window.location.hostname;
	return host === "github.io" || host.endsWith(".github.io");
}

function shouldUsePyPI() {
	// Dev override: append ?pypi=1 (or ?pypi=true) to force PyPI install even when
	// running locally. This is useful for testing the GitHub Pages code path.
	const params = new URLSearchParams(window.location.search);
	if (params.has("pypi")) {
		const v = params.get("pypi");
		return (
			v === null ||
			v === "" ||
			v.toLowerCase() === "1" ||
			v.toLowerCase() === "true"
		);
	}
	return isGitHubPages();
}

async function runPythonFile(pyodideInstance, relativePath) {
	const url = new URL(relativePath, window.location.href).toString();
	const res = await fetch(url, { cache: "no-store" });
	if (!res.ok) {
		throw new Error(
			`Failed to fetch Python file: ${relativePath} (${res.status})`,
		);
	}
	const code = await res.text();
	await pyodideInstance.runPythonAsync(code);
}

async function installJusthtmlFromPyPI(pyodideInstance) {
	await pyodideInstance.loadPackage("micropip");
	await runPythonFile(pyodideInstance, "./py/install_latest_justhtml.py");
}

async function installJusthtmlFromLocalRepo(pyodideInstance) {
	// Load the local working tree version of justhtml by fetching the sources
	// from the repo and writing them into Pyodide's virtual filesystem.
	// This requires serving the repository root over HTTP.
	const baseUrl = new URL("/src/justhtml/", window.location.href).toString();
	const files = [
		"__init__.py",
		"__main__.py",
		"dom/builder.py",
		"core/__init__.py",
		"core/constants.py",
		"core/whitespace.py",
		"parser/context.py",
		"parser/encoding.py",
		"core/entities.py",
		"core/errors.py",
		"core/text.py",
		"core/types.py",
		"core/doctype.py",
		"serializer/markdown.py",
		"dom/__init__.py",
		"parser/__init__.py",
		"core/rawtext.py",
		"parser/engine.py",
		"sanitizer/__init__.py",
		"sanitizer/attributes.py",
		"sanitizer/css.py",
		"sanitizer/dom.py",
		"sanitizer/policy.py",
		"sanitizer/policy_defaults.py",
		"sanitizer/rawtext.py",
		"sanitizer/values.py",
		"sanitizer/url/__init__.py",
		"sanitizer/url/policy.py",
		"sanitizer/url/runtime.py",
		"sanitizer/url/spec.py",
		"selector/__init__.py",
		"selector/core.py",
		"serializer/__init__.py",
		"serializer/html.py",
		"parser/stream.py",
		"parser/scanner.py",
		"parser/options.py",
		"transforms/__init__.py",
		"transforms/compile.py",
		"transforms/linkify_core.py",
		"transforms/runtime.py",
		"transforms/linkify.py",
		"transforms/spec.py",
	];

	const rootDir = "/justhtml_local/justhtml";
	pyodideInstance.FS.mkdirTree(rootDir);

	for (const file of files) {
		const res = await fetch(`${baseUrl}${file}`, { cache: "no-store" });
		if (!res.ok) {
			throw new Error(
				`Failed to fetch local justhtml source: ${file} (${res.status})`,
			);
		}
		const content = await res.text();
		const targetPath = `${rootDir}/${file}`;
		const lastSlash = targetPath.lastIndexOf("/");
		if (lastSlash !== -1) {
			pyodideInstance.FS.mkdirTree(targetPath.slice(0, lastSlash));
		}
		pyodideInstance.FS.writeFile(targetPath, content);
	}

	await runPythonFile(pyodideInstance, "./py/use_local_repo.py");
}

async function installJusthtml(pyodideInstance) {
	// Use released builds on GitHub Pages, otherwise prefer the local working tree.
	if (shouldUsePyPI()) {
		await installJusthtmlFromPyPI(pyodideInstance);
		return;
	}

	await installJusthtmlFromLocalRepo(pyodideInstance);
}

function getRadioValue(name) {
	const el = document.querySelector(`input[name="${name}"]:checked`);
	return el ? el.value : "";
}

function setStatus(text) {
	document.getElementById("status").textContent = text;
}

function formatInitError(err) {
	if (err && typeof err === "object") {
		const name = err.name || (err.constructor ? err.constructor.name : "Error");
		const message = err.message ? String(err.message) : "";
		const stack = err.stack ? String(err.stack) : "";

		let out = `${name}${message ? `: ${message}` : ""}`;
		if (stack && !stack.includes(out)) out += `\n\n${stack}`;

		if (name === "SecurityError") {
			out +=
				"\n\nHint: this usually happens when running from `file://` or when the browser blocks local file access. Serve the repo over HTTP (for example `python -m http.server` from the repo root) and open the playground via `http://localhost/...`.";
		}

		if (
			name === "TypeError" &&
			message.toLowerCase().includes("failed to fetch")
		) {
			out +=
				"\n\nHint: local mode fetches `/src/justhtml/**/*.py` from the same origin. Make sure you are serving the repository root over HTTP and not only the `docs/` folder.";
		}

		return out;
	}

	return String(err);
}

function setEnabled(enabled) {
	uiEnabled = enabled;
	const ids = [
		"input",
		"selector",
		"safe",
		"cleanup",
		"pretty",
		"indentSize",
		"textSeparator",
		"textStrip",
	];

	for (const id of ids) {
		const el = document.getElementById(id);
		if (el) el.disabled = !enabled;
	}

	for (const el of document.querySelectorAll('input[name="parseMode"]')) {
		el.disabled = !enabled;
	}
	for (const el of document.querySelectorAll('input[name="outputFormat"]')) {
		el.disabled = !enabled;
	}
}

function scheduleRerender() {
	if (!renderFn) return;
	if (!uiEnabled) return;

	if (scheduledRun) clearTimeout(scheduledRun);
	scheduledRun = setTimeout(() => {
		scheduledRun = null;
		void run();
	}, 80);
}

function updateVisibleSettings() {
	const outputFormat = getRadioValue("outputFormat");
	const htmlSettings = document.getElementById("htmlSettings");
	const textSettings = document.getElementById("textSettings");

	htmlSettings.hidden = outputFormat !== "html";
	textSettings.hidden = outputFormat !== "text";
}

function updateFragmentControls() {
	// Fragment mode uses default div context
}

async function initPyodide() {
	setEnabled(false);
	setStatus(STATUS.INIT);

	pyodide = await loadPyodide({
		indexURL: "https://cdn.jsdelivr.net/pyodide/v0.26.2/full/",
	});

	setStatus(STATUS.INSTALL);
	await installJusthtml(pyodide);

	await runPythonFile(pyodide, "./py/render.py");
	renderFn = pyodide.globals.get("render");
	if (!renderFn) {
		throw new Error(
			"Python function `render` was not defined by ./py/render.py",
		);
	}

	setStatus(STATUS.READY);
	setEnabled(true);

	updateVisibleSettings();
	updateFragmentControls();
	void run();
}

async function run() {
	if (!renderFn) return;

	setStatus(STATUS.RUNNING);
	setEnabled(false);

	const html = document.getElementById("input").value;
	const parseMode = getRadioValue("parseMode");
	const selector = document.getElementById("selector").value.trim();
	const outputFormat = getRadioValue("outputFormat");

	const safe = document.getElementById("safe").checked;
	const cleanup = document.getElementById("cleanup").checked;
	const pretty = document.getElementById("pretty").checked;
	const indentSize = document.getElementById("indentSize").value;

	const textSeparator = document.getElementById("textSeparator").value;
	const textStrip = document.getElementById("textStrip").checked;

	const result = renderFn(
		html,
		parseMode,
		selector,
		outputFormat,
		safe,
		cleanup,
		pretty,
		indentSize,
		textSeparator,
		textStrip,
	).toJs({ dict_converter: Object.fromEntries });

	if (result.ok) {
		setOutput(result.output || "", outputFormat, true);
		setErrors(result.errors || []);
		setStatus(STATUS.READY);
	} else {
		const message =
			result.errors && result.errors.length > 0
				? result.errors.join("\n")
				: "Error";
		setOutput(message, "text", false);
		setErrors(result.errors || []);
		setStatus("Error");
	}

	setEnabled(true);
}

document.getElementById("input").addEventListener("input", scheduleRerender);
document.getElementById("selector").addEventListener("input", scheduleRerender);

for (const el of document.querySelectorAll('input[name="outputFormat"]')) {
	el.addEventListener("change", () => {
		updateVisibleSettings();
		scheduleRerender();
	});
}

for (const el of document.querySelectorAll('input[name="parseMode"]')) {
	el.addEventListener("change", () => {
		scheduleRerender();
	});
}

document.getElementById("safe").addEventListener("change", scheduleRerender);
document.getElementById("cleanup").addEventListener("change", scheduleRerender);
document.getElementById("pretty").addEventListener("change", scheduleRerender);
document
	.getElementById("indentSize")
	.addEventListener("change", scheduleRerender);
document
	.getElementById("textStrip")
	.addEventListener("change", scheduleRerender);
document
	.getElementById("textSeparator")
	.addEventListener("change", scheduleRerender);

initPyodide().catch((e) => {
	setEnabled(true);
	setStatus("Init failed");
	setOutput(`Init failed:\n\n${formatInitError(e)}`, "text", false);
});
