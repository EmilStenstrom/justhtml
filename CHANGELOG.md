# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [3.25.1] - 2026-12-30

### Fixed

- Match browser tree construction for malformed document and frameset tags,
  HTML inside SVG and MathML, template cells, and table whitespace.
- Preserve newlines after comments in `pre` and `listing`, and avoid inserting
  empty formatting elements for ignored NULs or empty `plaintext` elements.

## [3.25.0] - 2026-12-29

### Security

- Prevent quoted CSS comment markers from hiding resource loads in inline
  styles and `<style>` elements allowed by custom policies.
- Bound parser lookahead when nested SVG or MathML elements require full HTML parsing.
- Keep Markdown code literal across deeply nested lists and images inside
  emphasis. Prevent nested links from exposing a destination as Markdown text.

## [3.24.0] - 2026-12-27

### Security

- Keep code literal in `to_markdown()` across line breaks, nested blocks and
  raw HTML images when rendering Markdown with raw HTML enabled.

## [3.23.0] - 2026-12-26

Thanks to @Paradoxicaly for reporting the trailing hash issue in #110 and contributing a fix. That work grew into a broader Markdown compliance release covering CommonMark and GitHub Flavored Markdown.

### Fixed

- Preserve trailing hashes in Markdown headings, including `C#` and hashes before line breaks.
- Keep nested and adjacent emphasis intact, including next to punctuation and Unicode symbols.
- Preserve whitespace in code and avoid adding spaces between adjacent code spans.
- Keep adjacent lists separate and thematic breaks inside their list items.
- Prevent GitHub Flavored Markdown from treating literal table separators, tildes and HTTP, HTTPS, FTP and www addresses as markup or links.

## [3.22.0] - 2026-12-25

### Performance

- Avoid repeated sibling scans in attribute transforms such as `SetAttrs("li ~ li", ...)`, including when the default sanitizer runs in the same pass.

### Fixed

- Match nested descendants and try earlier ancestors and siblings when the nearest candidate fails the rest of a selector. Thanks to @ardazeybek-dev for reporting the descendant cache bug in #109.
- Keep document and fragment nodes out of element selectors, handle quoted parentheses in functional pseudo-classes, and respect HTML and SVG case rules for selector names and attribute values.
- Preserve non-ASCII letters in parsed tag and attribute names in both the DOM and event stream.
- Recheck selector targets after earlier transforms edit attributes or tree content.

## [3.21.1] - 2026-12-25

### Security

- Render playground output as text nodes so highlighting preserves literal HTML and Markdown without parsing them as markup.
- Buffer adjacent parser text chunks so text-node merging does not repeatedly copy accumulated content.
- Reject additional noncanonical numeric hosts in URL allowlists and normalize proxy parameters before validating them.
- Keep projected raw text buffered while checking frameset eligibility.
- Reject proxy endpoints with an empty fragment delimiter.
- Escape surrogate code units in JavaScript string output so it can be encoded as UTF-8.

### Fixed

- Reject abbreviated CLI flags, conflicting safety options and empty selectors or output paths. Finish serialization before opening output files and report file errors on stderr.
- Reject invalid selector budgets and enforce zero limits on the first list entry and complex selector part.
- Merge whitespace-separated attribute tokens without duplicates, preserve their order and avoid repeated scans. Normalize transform tag lists and reject single strings used as lists of patterns or tokens.
- Validate sanitizer and CSS allowlists before use, preserve one-pass attribute rules and deduplicate individual forced link relation tokens.
- Normalize URL rule keys, hosts and schemes consistently, copy caller-owned collections and reject ambiguous or mistyped URL policy settings at construction.
- Reject unsupported pseudo-classes and malformed pseudo-class arguments when compiling transform selectors, including inside `:not()`.
- Apply selector length and list limits to plain tag lists in `Drop` before optimizing removal.
- Merge a `<body>` start tag inside SVG or MathML into the existing body instead of inserting a nested `<body>` element when sanitizing, and keep it from letting a later `<frameset>` replace the body.
- Support the documented `:nth-last-child()` and `:nth-last-of-type()` selectors, which raised `SelectorError: Unsupported pseudo-class`.

## [3.21.0] - 2026-12-13

### Security

- Use indexed table scope lookups to keep end-tag processing bounded on deep HTML trees.
- Use indexed stack lookups during table and template recovery.
- Use indexed scope checks for additional end-tag recovery paths.
- Track the nearest open HTML element directly during foreign-content recovery.
- Use indexed scope checks when recovering list and definition-list items.
- Avoid repeatedly copying source text when placing comments after the document body.
- Neutralize raw-text closing tags across DOM node boundaries in compact and pretty HTML output.
- Replace lone Unicode surrogates in Markdown destinations and percent-encoded URLs to avoid encoding errors.
- Validate complete HTML names and keep long tag and attribute names out of the serializer caches.

## [3.20.0] - 2026-12-13

### Security

- Escape literal exclamation marks in Markdown text so adjacent links cannot render as images and bypass the image URL policy.

## [3.19.0] - 2026-12-11

### Security

- Encode character references in Markdown link destinations so renderers cannot change a URL after sanitization.
- Escape the brackets around Markdown link labels with no destination so adjacent text cannot turn them into links.
- Encode line breaks and Markdown punctuation in raw table and image HTML so renderers preserve those values as data.
- Keep literal less-than signs in HTML text runs to avoid quadratic parsing time from repeatedly copying text nodes.

### Fixed

- Preserve leading whitespace in template column groups before non-whitespace text closes the group.

## [3.18.0] - 2026-11-23

### Security

- Prevent quadratic Markdown serialization of deeply nested emphasis in untrusted HTML, including multiline content, and bound list indentation composed across inline wrappers. Reported by Amit Carmon ([@AmitCa10](https://github.com/AmitCa10)).
- Omit nested script, style, and textarea elements when converting tables and code to Markdown (#106).

### Performance

- Defer nested Markdown inline output and list indentation until final rendering, avoiding repeated copies of descendant content.

### Fixed

- Preserve template content ownership when splicing its children, so DOM mutations still reject cycles (#105).
- Escape Markdown block markers that become active after HTML whitespace collapses, and preserve links with backslashes in their destinations (#104).

## [3.17.1] - 2026-11-14

### Fixed

- Keep paragraphs, code blocks, and nested lists inside their Markdown list items, using continuation indentation based on each marker's width (#103).

## [3.17.0] - 2026-11-09

### Security

- Restrict decimal character references to ASCII digits, preventing uncaught conversion errors on Unicode digit lookalikes in text and attributes, including the event stream API.

### Fixed

- Decode legacy named character references before non-ASCII characters in attributes, using HTML's ASCII alphanumeric boundary rules.
- Preserve Unicode digit lookalikes when escaping Markdown ordered-list markers.

## [3.16.0] - 2026-10-26

### Added

- Allow `True` in `allowed_css_properties` mappings to mix properties using normal sanitizer checks with properties restricted by literal or regex value rules.

### Fixed

- Process a leading NUL through document and head recovery before discarding it in the body, including text mixed with character references. Preserve following body whitespace, head-element placement, and text source locations.
- Keep whitespace after `</head>` under `<html>` until body content begins, including encoded whitespace and whitespace followed by other text in the same token.

## [3.15.0] - 2026-10-24

### Added

- Allow per-attribute literal and `Regex(...)` value allowlists in `allowed_attributes`, preserving URL and inline-style validation.
- Allow per-property CSS value allowlists with literal strings and `Regex(...)` patterns, including explicit permission for CSS variable references.

### Security

- Keep script scanning linear across repeated HTML comment markers, including with default sanitization and the event stream API.
- Bound Markdown list indentation to prevent quadratic output expansion from deeply nested lists.
- Reject non-ASCII IPv4 octets during linkification without raising conversion errors on Unicode digit lookalikes.

### Fixed

- Keep whitespace after a `<base>`, `<link>` or `<meta>` that implies the `<head>` in the head, including when sanitization removes the metadata element.

## [3.14.0] - 2026-10-22

### Fixed

- Ignore NUL after a less-than sign in HTML text and in CDATA at HTML/MathML integration points, while preserving foreign-text and RAWTEXT replacement rules.
- Preserve non-ASCII whitespace in class and attribute tokens, selector identifiers, HTML cleanup, and pretty output.
- Apply ASCII whitespace rules to CSS declarations, URL lists, encoding labels, and streamed doctypes.
- Reject malformed `:nth-child()` / `:nth-of-type()` formulas without accepting Unicode digits or Python integer syntax.
- Keep a `<button>` nested when an `object`, `applet`, `marquee`, table cell, caption or integration point separates it from an open `<button>`, instead of closing the outer one across that scope boundary.

### Performance

- Share class and attribute token sets within selector queries and allocate attribute caches only when needed.

## [3.13.1] - 2026-10-12

### Fixed

- Honor root attribute overrides when deeply cloning nodes, elements, and templates.
- Preserve HTML5 frameset eligibility after ordinary body elements, comments, and raw-text content (#92).
- Exclude doctypes from element selectors, direct matching, and structural sibling indexing (#93).
- Keep definition-list items open across intervening special elements such as `search`.
- Block frameset replacement after literal or character-reference replacement characters in foreign content.

## [3.13.0] - 2026-09-30

### Fixed

- Prevent `Linkify(skip_tags=())` from repeatedly linkifying the text inside its own generated anchors (#86).

## [3.12.0] - 2026-09-27

### Fixed

- Match HTML5 form recovery in template fragments, including nested and misnested forms.
- Preserve frameset eligibility when sanitized parsing omits template wrappers from body content.

## [3.11.3] - 2026-09-27

### Fixed

- Apply earlier transforms to allowed children hoisted when sanitization removes a parent (#85).
- Drop foreign subtrees inside disallowed HTML parents in the default parsing path.

## [3.11.2] - 2026-08-27

### Fixed

- Preserve content following closed `script` or `style` elements in dropped SVG and MathML subtrees when parsing
  fragments with a custom sanitization policy.
- WPT update: Foster invalid row content correctly when a disallowed template appears inside a table.

## [3.11.1] - 2026-08-16

### Fixed

- Preserve rendered word separation when pretty HTML serialization normalizes a newline next to an inline element.

## [3.11.0] - 2026-08-07

### Performance

- Answer the open-elements scope check from a maintained name count before looking for a boundary, and settle target and boundary in one bounded pass on the shallow stacks that ordinary documents keep. The check runs several times per token, and the count returns outright on about two thirds of the calls (thanks @kevin-hua-kraken in #76).

### Security

- (Severity: Low) Bound Markdown blockquote prefix depth and avoid repeatedly splitting and copying accumulated
  inner output. Deeply nested blockquotes containing many block nodes now serialize in linear rather than
  super-quadratic time.
- (Severity: Low) Bound the total DOM expansion performed when many `selectedcontent` markers project the same
  large option subtree. Crafted input can no longer multiply marker count by option size into quadratic time and
  memory use.
- (Severity: High) Prevent `selectedcontent` projection in the default fused sanitizer from cloning deferred
  disallowed foreign content back into the output, where SVG or MathML event handlers could execute.
- (Severity: Low) Re-record only the slot that changed when the adoption agency clones a formatting element back onto the open-elements stack, instead of rebuilding the whole position index. Since 3.10.0, markup nesting a formatting element between the end tag's subject and the furthest block, such as `"<b><i><div></b>" * n`, took time quadratic in its length -- about 3.7x longer than 3.9.0 on the same input.

### Fixed

- Preserve collapsed whitespace at `a`, `b`, `strong`, `em`, and `i` boundaries in Markdown output without adding
  duplicate spaces after heading or list markers.

## [3.10.1] - 2026-07-25

### Performance

- Answer the pretty-printer's "does this subtree contain a block element" question with a lazy per-run memo behind a bounded direct walk, rather than classifying every subtree in the document before serializing. Small subtrees -- nearly all of them -- no longer pay for an answer recorded for each of their descendants, which recovers about 8% of `to_html()` time on the web100k benchmark.

### Fixed

- Keep the open-elements position index consistent when a node is inserted below the top of the stack, or when the stack grows past the indexing depth through such an insertion. Since 3.10.0, misnested formatting markup below about thirty levels of nesting could raise `IndexError` instead of parsing, for example `"<div>" * 30 + "<i><blockquote><ul></i>"`.

## [3.10.0] - 2026-07-25

### Performance

- Keep parsing, sanitization, deep cloning, pretty serialization, streaming, and diagnostic collection linear for deeply nested or repeatedly misnested adversarial input by indexing parser state and avoiding repeated subtree and sibling walks (thanks @kevin-hua-kraken in #72).

### Security

- (Severity: Low) Bound parser and sanitizer work for crafted deep nesting, foreign-content end tags, active formatting recovery, template cleanup, and nested disallowed wrappers that could previously trigger quadratic processing.

### Fixed

- Make `append_child()`, `insert_before()`, and `replace_child()` splice `DocumentFragment` children into the target and empty the fragment, matching DOM behavior (thanks @jph00 in #68).
- Preserve literal text when serializing the legacy raw-text elements `iframe`, `noembed`, `noframes`, and `xmp`, so parsing serialized output recovers the same text (thanks @jph00 in #70).
- Minimize name-matching attribute values only for boolean attributes, preventing ordinary attributes such as `id="id"` from changing value during serialization (thanks @jph00 in #69).

## [3.9.0] - 2026-07-20

### Performance

Combined, the changes below reduce default-constructor parse time by about 9.5% relative to 3.8.0, on top of that release's 40% reduction from 3.7.1.

- Speed up the default `JustHTML()` constructor by about 3% on the web100k parser benchmark by moving the common text and compiled-attribute paths into their callers and avoiding full active-formatting bookkeeping for uncomplicated first entries.
- Reduce another 1.2% of default-constructor parse time by dispatching start and end tags before uncommon markup and removing redundant CDATA probes and regular-expression offset lookups while skipping dropped subtrees.
- Reduce default-constructor parse time by another 2% on a 1,000-document web100k sample by clearing stale foreign-context scan state, using C-level membership for ASCII tag dispatch, and inlining bounded case-insensitive raw-text matching.
- Reduce default-constructor parse time by another 3.6% on a 1,000-document web100k sample and shrink ordinary element nodes by one third by lazily allocating source-location metadata and bypassing adaptive stack bookkeeping for shallow end-tag mutations.

## [3.8.0] - 2026-07-19

### Performance

On the web100k parser benchmark (1,000 documents, three iterations), the default `JustHTML()` constructor now completes in 13.020 seconds rather than 21.648 seconds in 3.7.1: a 40% reduction in parse time, or about 1.7× higher throughput.

- Speed up the default `JustHTML()` constructor by compiling common start/end-tag and URL-sanitization decisions, and by folding only names that the parser encounters instead of copying and lowercasing the full input.
- Reduce tree-construction overhead by adaptively tracking open elements, removing completed formatting entries without leaving tombstones, and deferring formatting-attribute signatures until duplicate tracking actually needs them.
- Remove redundant constructor-path work for discarded end-tag attributes, canonical attribute names, shallow non-paragraph stack updates, active-formatting bookkeeping, and parser state that could never become active.
- Cut fixed default-constructor overhead by reusing built-in execution plans, skipping no-op finalization and error-list work, lazily allocating formatting indexes, and collapsing duplicate shell, mode, and end-of-input state.
- Collapse common start-tag and text insertion-mode checks into synchronized state flags, avoiding repeated condition ladders in the default `JustHTML()` constructor.
- Avoid open-elements membership scans for ordinary HTML insertions and batch large disallowed-wrapper projections instead of repeatedly searching and shifting the same child lists.
- Remove already-resolved sanitizer insertion, unknown-tag condition ladders, template-mode lookups, and wrapper-list copies from the default `JustHTML()` constructor path.

### Security

- (Severity: Low) Keep sanitization projection linear for large runs of disallowed sibling wrappers and avoid depth-proportional parent validation for nested wrappers. Previously, crafted wrapper-heavy HTML could make the default `JustHTML()` constructor take quadratic time.

## [3.7.1] - 2026-07-17

### Fixed

- Make `CollapseWhitespace(...)` trim text at block-sibling and line-break boundaries, including `<pre>`, `<hr>`, and `<br>`.
- Preserve visible spacing around closed dialogs and hidden elements while ignoring comments, processing instructions, empty text nodes, and native non-rendering elements when locating rendered siblings.
- Collapse whitespace across adjacent text runs exposed by transforms such as `Unwrap(...)` and `DropComments(...)` without merging the text nodes.

## [3.7.0] - 2026-07-15

### Fixed

- Keep templates open in the head when they contain a processing instruction, matching the latest web-platform-tests tree-construction fixture.

### Changed

- Refresh the web-platform-tests tree-construction fixtures and comparison scores.
- Make the correctness benchmark skip an optional `html5-parser` installation when its libxml2 ABI conflicts with `lxml`.

## [3.6.1] - 2026-07-13

### Fixed

- Keep processing instructions inside a scripting-disabled head `noscript`, and process them in body mode inside templates as required by the latest WHATWG parsing rules.

### Changed

- Move raw parser input/output regressions from Python unit tests into the shared tree-construction fixture format.

## [3.6.0] - 2026-07-13

### Fixed
Note: The below are all minor parsing differences found when diffing against Chromium output, that is not covered in WPT's html5 parsing tests.

- Add a formatting element that breaks out of foreign content (such as `<i>` inside `<svg>`) to the active formatting list, so it is reconstructed later. Previously, the breakout element was inserted but not tracked, so `<b><svg><i></b>z` dropped the reconstructed `<i>` around the trailing text and `<svg><code><h2></code>` lost the reconstructed `<code>`.
- Start the body for a `<noscript>` start tag in the "after head" insertion mode instead of re-entering the head. The after-head metadata list does not include noscript, so markup such as `</head><noscript>` now places the element in the body.
- Hand an end tag to the HTML rules when the foreign-content end-tag walk reaches a matching HTML element, rather than popping the foreign elements above it. Previously, `<form><math></form>` popped the `<math>` along with the form instead of splicing only the form out of the stack.
- Clear back to the template contents before opening table structure in a template with no table element, so an open caption is closed. Previously, `<template><caption><tr>` nested the row inside the caption instead of making it a sibling.
- Switch the "in template" mode into the body for a non-head raw-text or RCDATA start tag (`iframe`, `noembed`, `xmp`, `textarea`), which are dispatched before the template-mode handler. Previously, a following table-structure tag such as the `<td>` in `<template><xmp></xmp><td>` created a spurious cell instead of being dropped.
- Ignore a `</td>` or `</th>` end tag in a template cell when the matching cell type is not in table scope. Previously, `<template><td></th>x` closed the `<td>` on the mismatched `</th>`, so the following text became a sibling instead of staying in the cell.
- Insert a non-breakout HTML-named start tag inside foreign content as a foreign element without running HTML in-body recovery. Foreign elements sharing a name with an HTML scope boundary or table foster target (an SVG or MathML `td`, `tr`, `caption`, ...) no longer stop scope walks or foster their children out. Previously, markup such as `<p><svg><article>`, `<p><math><td><listing>`, and `<table><math><tr><d>` broke out of or escaped the foreign subtree.
- Ignore `</body>` and `</html>` whenever a select is open, not only when the select holds just options. Previously, an element retained inside the select (as in `<select><o></body><!--x-->`) let the end tag switch to the after-body mode, moving following content out of the select.
- Close a raw-text or RCDATA element when its end tag name is terminated by `/` or a space even without a closing `>`. Previously, `<style></style/x` kept the unterminated end tag as text and left the element open.
- Do not reconstruct the active formatting elements for `rb`, `rp`, `rt`, or `rtc` start tags. Previously, `<div><tt></div><rt>` wrapped the `<rt>` in a stale `<tt>` instead of inserting it directly.
- Ignore `</form>` when the form element is not in scope, such as behind an open `<table>`. Previously, `<form><table></form><table>` removed the form from the stack, so the following table became a sibling of the form instead of nesting inside it.
- Respect special-element blocking for generic end tags inside a template. Previously, `<template><dialog><object></dialog>e` closed the dialog through the open `<object>` instead of ignoring the end tag, so following text escaped the object.
- Place a comment after an explicit `</head>` between the head and body even when the head contains a template. Previously, `<head><template></template></head><!--c-->` kept the comment inside the head.
- Process in-body `base`, `link`, and `meta` start tags with the in-head rules without reconstructing the active formatting elements. Previously, markup such as `<p><u><section><meta>` could wrongly wrap the metadata element in a stale formatting element instead of inserting it directly.
- Check the script-data-double-escape-start terminator against the real following character. Previously, a `<script` immediately followed by `</script>` inside a script (for example `<script><!--<script</script>`) entered the double-escaped state and swallowed the closing tag, leaving the script element unclosed.
- Pop foreign-content ancestors before applying the heading start-tag rule so a heading that breaks out of MathML or SVG closes an open heading. Previously, markup such as `<h1><math><h3>` nested the second heading inside the first instead of making it a sibling.
- Ignore `</html>` and `</body>` end tags in the "in select" insertion mode instead of switching to the after-body/after-html modes. Previously, markup such as `<select></html><!--c-->` moved trailing comments out of the still-open select to the document level.
- Restrict character foster parenting to HTML table elements. Previously, a foreign SVG or MathML element that merely shared a name with a table foster target (such as an SVG `<tr>`) had following text foster-parented out of the foreign subtree instead of kept as its child, as in `<table><svg><tr>n`.
- Force quirks mode when a doctype has trailing junk after its name without a PUBLIC or SYSTEM keyword. Previously, `<!DOCTYPE html foo>` was treated as no-quirks, so a following `<table>` incorrectly closed an open `<p>`.
- Ignore end tags other than `</template>` in the "in template" insertion mode. Previously, the `</br>` special case still ran, so `<template></br>` created a stray `<br>` inside the template contents.
- Let table-scoped end tags follow the foreign-content end-tag algorithm when the current node is a MathML or SVG element. Previously, an end tag such as `</th>` inside foreign content was routed to HTML table recovery, so `<svg><th><o></th>0` left the foreign cell open and misplaced the following text.
- Ignore `</body>` and `</html>` when no body element is in scope. Previously, an open scope marker such as `<marquee>`, `<object>`, or `<applet>` did not prevent the switch to the after-body mode, so following content such as a comment in `<marquee></body><!--x-->` was placed outside the still-open element.
- Close an escaped script comment on `<!-->`, whose `<!--` dashes already count toward the `-->`. Previously, `<script><!--><script></script>` treated the following `<script>` as a double-escape start and swallowed the closing tag, leaving the script element unclosed.
- Push active-formatting markers only for HTML scope-marker elements. A foreign element sharing a name such as an SVG or MathML `<td>` no longer pushes a marker that would linger after the element is popped and block later formatting reconstruction, as in `<p><a><math><td></td><listing>U`.

## [3.5.0] - 2026-07-13

### Changed
- Add contributor guidance for documentation examples, security and availability reviews, releases, and a new `PERFORMANCE.md` workflow for measuring and testing performance improvements.
- Add TurboHTML to the correctness benchmarks, and refresh the comparison guide with current Python-parser and browser-engine scores. Many dropped because of the new tests around processing instructions.
- Run CI against the latest WPT tree-construction fixtures rather than a pinned revision.

### Fixed
Note: The below are all minor parsing differences found when diffing against Chromium output, that is not covered in WPT's html5 parsing tests.

- Ignore null-plus-whitespace character runs in the post-doctype document shell before creating the body. Previously, removing the null after classification could leave a spurious newline in `<body>`.
- Ignore late `<head>` start tags after body text even when the fast text path has not marked body mode explicitly. Previously, following metadata could be moved from the body back into the head.
- Limit doctype tokenization whitespace to the HTML ASCII whitespace set. Previously, non-ASCII spaces such as NBSP could be discarded instead of becoming part of the doctype name.
- Preserve the `frameset-ok` state across empty active-formatting elements. Previously, markup such as `<i><frameset>` could retain an empty body instead of replacing it with the frameset.
- Keep comments following implied head metadata in the head. Previously, `<meta><!--...-->` could place the comment before the document element.
- Exit column-group mode before reprocessing malformed end tags. Previously, `<table><colgroup></p>` could leave a paragraph inside the colgroup instead of foster-parenting it before the table.
- Keep foreign elements named `colgroup` out of HTML table recovery. Previously, text following SVG or MathML `<colgroup>` could become a sibling instead of its child.
- Keep form controls in template contents when a template appears inside `<select>`. Previously, an `<input>` could prematurely close the outer select.
- Keep initial-template recovery in the head insertion mode after `</template>`. Previously, following head whitespace could be discarded.
- Match the latest WPT processing-instruction tree expectations, including empty data fields and the `<?#` bogus-comment case.
- Close an open template `<colgroup>` before processing following script and style tags. Previously, those tags could be incorrectly inserted inside the column group.
- Recover table-body start tags correctly inside templates. Previously, a following `<colgroup>` could be discarded instead of closing the current table body.
- Close template table bodies before handling `</table>`. Previously, following content could remain incorrectly nested inside `<tbody>`.
- Close template rows before handling `</table>`. Previously, following nested templates could remain incorrectly nested inside `<tr>`.
- Ignore nested table starts in template table modes that have no open table. Previously, malformed input could create a spurious empty `<table>`.
- Resume template body recovery after `<title>`. Previously, invalid table-structure tags following a template title could create incorrect table nodes.
- Resume template body recovery after base and noframes head-content tags. Previously, invalid following table-structure tags could create incorrect table nodes.
- Apply phantom paragraph recovery inside templates. Previously, an unmatched `</p>` could be incorrectly ignored.
- Keep unmatched `</p>` ignored in the template initial insertion mode.
- Keep template table-body recovery scoped to an open table. Previously, a nested table token could close and duplicate synthetic table bodies.
- Preserve open template tables when closing a select. Previously, following option content could be placed outside the select.

## [3.4.0] - 2026-07-11

### Security
- (Severity: Low) Bound named character-reference lookup to the finite HTML entity tables. Previously, a malformed `&` followed by a long alphanumeric run caused repeated shrinking-prefix allocations and lookups, making parsing quadratic and allowing denial of service before sanitization.
- (Severity: Low) Cap diagnostics retained by `JustHTML(...)` with the new `max_errors` option (default: 1000), including parser, sanitizer, raw-text, and transform findings. Previously, input containing many independently malformed characters or unsafe constructs could allocate an unbounded number of `ParseError` objects.
- (Severity: Low) Index active-formatting entries by signature within each HTML5 Noah's Ark marker segment, retiring superseded entries lazily and compacting in bounded batches. Previously, repeated fourth occurrences across many formatting signatures rescanned and shifted the active-formatting list, allowing quadratic parsing of crafted HTML.
- (Severity: Low) Avoid unbounded integer conversion for untrusted `srcset` width descriptors, URL host validation, and `Linkify(...)` URL ports. Previously, inputs with more decimal digits than Python permits in `int()` could raise an uncaught `ValueError` during sanitization or linkification.
- (Severity: Low) Bound pretty-print indentation and avoid repeatedly copying nested serialized output. Previously, serializing deeply nested untrusted HTML with the default `to_html()` settings could consume quadratic time and memory.
- (Severity: Low) Compact sibling lists when applying a tag-only `Drop(...)` transform. Previously, dropping many matching untrusted sibling elements shifted the remaining list after every removal, making transform execution quadratic.

## [3.3.0] - 2026-07-04

### Changed
- Document that `Linkify(...)` must run before an explicit `Sanitize(...)` in a transform list, not after, and correct the `clean_url_value()` example to escape the returned value with `escape_attr_value()` before embedding it in HTML. Previously, the docs suggested orderings that silently skip URL-policy validation on Linkify-generated links, and separately claimed `clean_url_value()` output needed no further escaping for HTML attribute embedding.

### Fixed
- Copy `override_attrs` when cloning a node instead of storing the caller's dict by reference. Previously, calling `clone_node(override_attrs=...)` more than once with the same dict (or holding onto that dict after cloning) produced clones that aliased the same attribute dictionary, so mutating one clone's attributes silently mutated another clone or the caller's own dict.

### Performance
- Avoid rescanning the entire open-elements stack for every unmatched end tag inside foreign (SVG/MathML) content in the streaming parser (`stream()`), by tracking open-element name counts the same way the main parser engine does. Previously, a run of unmatched end tags deep inside foreign content was quadratic in the depth of nesting.
- Bound `Linkify(...)`'s email-candidate pattern to RFC 5321's 64-octet local-part limit instead of an unbounded match. Previously, the greedy local-part match followed by a required (and often absent) `@` forced a full-length backtrack at every candidate start position, making long "@"-free runs of otherwise email-local-part-legal text (such as repeated dotted-numeric tokens) quadratic to scan.
- Share cached sibling/ancestor lookups across nodes when matching structural selectors (`:nth-child`, sibling combinators) in custom `EditAttrs(...)`/`SetAttrs(...)`-style transform pipelines, the same way `query()` already does. Previously, each node rebuilt this data from scratch, making structural-selector transforms quadratic over documents with many siblings. Sharing is only enabled when every transform in the pipeline is provably attribute-only; a pipeline that also uses `Edit(...)`, `Decide(...)`, `Drop(...)`, `Linkify(...)`, or similar structure-changing transforms is unaffected and keeps its previous (already correct) behavior.
- Access the parser's open-elements stack through a plain attribute again instead of a property, removing a Python-level function call from one of the hottest paths in tree construction.

### Security
- (Severity: Low) HTML-escape a literal `&` left over after percent-encoding a URL for the `HTMLContext.URL` serialization context (used for `href`/`src`-style attributes). Previously, a URL containing a legacy (no-semicolon) named HTML entity immediately after a decoded `&` could be interpreted differently once embedded in an HTML attribute and re-parsed by a browser than what was validated.

## [3.2.0] - 2026-07-04

### Changed
- Use the web platform html5 treebuilder tests from WPT for tree-construction compliance fixtures.

### Fixed
- Preserve HTML processing-instruction nodes in unsanitized parsing while keeping default-safe sanitization comment-like and conservative, and neutralize `>` in serialized processing-instruction data so a hand-built DOM or a policy that preserves comment-like nodes cannot serialize a processing instruction that a browser parses as a bogus comment terminating early and exposing following markup.
- Keep raw-text, RCDATA, doctype, and foreign-content CDATA scans aligned after Unicode characters whose Python lowercase mapping changes length or becomes ASCII. Previously, content such as `İ` before a later `<script>` close tag could make the parser miss the real end tag and treat following markup as raw text.

### Performance
- Short-circuit open-elements-stack scope checks (`<p>`, `<li>`, `<dd>`/`<dt>`, table-cell scoping, and similar) when the target element isn't open anywhere on the stack, avoiding quadratic parse time for deeply nested common block elements such as `<div>`, `<table>`, `<section>`, and heading tags.

### Security
- (Severity: Low) Reject numeric character references with more digits than any valid Unicode code point could have before converting them to an integer. Previously, a decimal reference such as `&#` followed by thousands of digits could crash parsing with an uncaught `ValueError` before sanitization, since Python limits decimal string-to-integer conversion length.
- (Severity: Moderate) Prioritize a byte-order mark over a caller-declared transport encoding when decoding byte input, matching the HTML encoding-sniffing algorithm. Previously, passing an explicit `encoding=` alongside untrusted bytes that began with a BOM for a different encoding could make JustHTML decode and sanitize content differently than a browser does, letting markup such as `<script>` pass through undetected while a browser executes it under the BOM-indicated encoding.

## [3.1.0] - 2026-07-02

### Changed
- `CollapseWhitespace(...)` now trims leading and trailing whitespace at block-container edges by default. Pass `trim_blocks=False` to keep the previous html5lib-like behavior, or customize `block_tags=(...)` for project-specific block containers.
- Document that DOM insertion methods adopt existing nodes, and show how to clone nodes before appending when using parsed DOMs as templates.

### Fixed
- Apply explicit `UrlPolicy.allow_rules` to custom URL attributes in constructor sanitization and `DropUrlAttrs(...)`. Previously, rules such as `("el-custom", "data-url")` were ignored unless the attribute name was one of JustHTML's built-in URL sinks.
- Restore strict-mode reporting for unexpected `</p>` end tags after implicit paragraph closure.

### Performance
- Speed up pretty HTML serialization for direct text-only elements, repeated tag/attribute names, and common empty-attribute elements; reduce repeated selector name normalization and hot parser namespace checks; and fix the real-world profiler script when run directly.
- Speed up parser URL sanitization for common lowercase `http://` and `https://` attributes.

## [3.0.0] - 2026-06-21

JustHTML 3.0.0 ships a new parser core. The old tokenizer and tree-builder are now one integrated system, which makes the parser much faster while keeping browser-style HTML5 recovery and default-safe behavior intact. In practice, this release is mainly about getting materially better performance without asking most users to change how they use the library.

The breaking part is narrow: if you do not depend on `doc.errors` or on the exact diagnostic details raised by `strict=True`, this release should behave like a faster, more robust JustHTML. If you do depend on parser diagnostics, expect different error codes, counts, locations, and ordering from the old implementation.

### Changed
- Replace the legacy tokenizer/tree-builder split with one plan-driven parser engine shared across sanitized, unsanitized, fragment, streaming, diagnostic, and source-location modes. This is a new parser architecture, not just an optimization pass: scanning, tree construction, and default-safe decisions now run as one coordinated system.
- BREAKING: Rework parser diagnostics around a smaller, higher-value built-in error set. `collect_errors=True` and `strict=True` still surface parser problems, but callers should expect different error codes, counts, locations, and ordering than the old tokenizer/tree-builder pipeline.

### Performance
- Deliver roughly a **2x parsing speedup** from the new fused engine while preserving browser-style HTML5 recovery behavior. The hot path now avoids the old tokenizer-to-treebuilder handoff, compiles default sanitizer decisions into parser tag actions, and scans projected attributes directly while parsing.

### Fixed
- Preserve HTML5 tree-construction behavior across foreign-content integration points, select/table recovery, framesets, plaintext formatting reconstruction, form-pointer handling, malformed comments, foreign attribute parsing, adoption-agency edge cases, and scope-repair bugs found through Chromium and html5lib differentials.
- Stabilize sanitization of malformed foreign-namespace rawtext structures so trailing HTML cannot be exposed by mutation-XSS reparsing.

### Breaking
- BREAKING: Error collection is no longer a compatibility surface for the legacy parser internals. Applications that assert on the exact contents of `doc.errors`, or on the specific exception details raised by `strict=True`, must update to the new diagnostic model. Other users should not need API changes for this release.

## [2.4.1] - 2026-06-21

### Fixed
- Prevent the leading-line-feed exception for `<pre>`, `<listing>`, and `<textarea>` from leaking past intervening non-character tokens and removing a later newline.
- Apply paragraph closing and leading-line-feed handling to `<pre>` and `<listing>` inside customizable `<select>` content.
- Preserve U+000C FORM FEED in HTML text like browsers do, while retaining its intentional conversion to a space in XML-coercion mode.

## [2.4.0] - 2026-06-20

### Fixed
- Handle `<hr>` using the HTML in-body void-element rules in delegated insertion modes, preserving following content in table cells and captions, closing open paragraphs, and acknowledging self-closing syntax.

## [2.3.0] - 2026-06-12

### Fixed
- Preserve pretty-printed paragraph line breaks when sanitization is disabled and comments are present in block containers.

### Performance
- Speed up tree construction scope checks by tracking open elements for common scoped element names.

### Changed
- Refactor tree-builder open-element bookkeeping and active-formatting entries without changing the public API.

## [2.2.0] - 2026-06-07

### Fixed
- Handle `<select><selectedcontent></selectedcontent></select>` without crashing when no `<option>` is present, replace selectedcontent fallback content during parser finalization, and avoid repeated selectedcontent subtree scans.
- Preserve source order and tag text when escape-mode sanitization handles disallowed rawtext/RCDATA elements with attributed or self-closing end tags.
- Make `stream()` use namespace-aware tokenizer context for SVG/MathML CDATA, rawtext decisions, self-closing foreign tags, and foreign end-tag stack updates.
- Use the correct initial tokenizer states for HTML fragment contexts such as `<title>`, `<textarea>`, `<script>`, `<style>`, and scripting-disabled `<noscript>`.
- Use HTML rawtext/RCDATA tokenizer states for text-like elements inside SVG/MathML HTML integration points and MathML text integration points.
- Generate implied end tags before removing `<form>` on `</form>` so following controls do not remain inside still-open descendants.
- Keep `<form>` elements inside `<template>` from claiming the global form pointer, including table-template form insertion.
- Close open `<p>` elements correctly around `<option>`, `<optgroup>`, `<hr>`, `<p>`, and `<div>` starts in `<select>` parsing.
- Close `<template>` correctly when `</template>` is seen while parsing inside `<select>`.
- Keep `</p>` and `</br>` foreign-content breakouts inside MathML text integration points such as `<mi>` and `<mtext>`.
- Align customizable `<select>` parsing with Chromium for phantom `</p>` handling and generic custom child elements.

### Security
- (Severity: Low) Strip invisible Unicode during URL sink validation even when general invisible-Unicode stripping is disabled. Previously, custom policies using `strip_invisible_unicode=False` could preserve scheme-obfuscated values such as `javascript\u200b:` in otherwise URL-validated attributes.

## [2.1.0] - 2026-06-06

### Performance
- Avoid quadratic work for deeply nested HTML during default sanitization by carrying foreign-content context through the transform traversal instead of rescanning each node's ancestors, and by short-circuiting repeated `<p>` scope checks when no `<p>` is open.
- Speed up default sanitization by constructing selector matchers only for transforms that actually need selector matching.
- Speed up sanitizer attribute and text cleanup by skipping URL-sink resolution for non-URL attributes and bypassing invisible-Unicode regex scans for ASCII values.
- Avoid unnecessary default work by skipping selectedcontent finalization when no `<select>` was parsed and by bypassing invisible-Unicode transform helper calls for ASCII node values.
- Skip the sanitizer rawtext hardening pass when the active policy cannot preserve `<script>` or `<style>` elements.

## [2.0.0] - 2026-05-24

### Changed
- BREAKING: Sanitization is now HTML-only. SVG and MathML are still parsed and tree-built when sanitization is disabled, but sanitizer output always drops foreign-namespace content. `SanitizationPolicy.drop_foreign_namespaces` has been removed.
  This removes a high-risk configuration surface where custom policies could preserve SVG/MathML while relying on JustHTML to understand every browser-active foreign-content feature. Recent hardening had to special-case SVG animation values, presentation attributes with `url(...)`, MathML URL attributes, foreign integration points, and mutation-XSS stabilization. Making sanitized output HTML-only gives the sanitizer one reviewable security model: foreign content can still be parsed for correctness, but it is not emitted from untrusted sanitization pipelines.
- BREAKING: Remove the public `tokenizer_opts` and `tree_builder` constructor hooks from `JustHTML(...)`. These were internal parser injection points rather than supported application configuration.
- BREAKING: Remove `to_test_format` from the top-level `justhtml` export. The html5lib fixture formatter remains available from `justhtml.serialize` for tests and conformance tooling.
- BREAKING: Remove the deprecated `safe=` alias from `JustHTML(...)`; use `sanitize=` instead.
- BREAKING: Remove the public `RewriteAttrs` alias; use `EditAttrs` instead.
- Reorganize the old top-level implementation modules into packages and normalize several package names. Code that stays on the public `from justhtml import ...` API is unaffected. Direct module-path imports are internal implementation details, are not a supported stability surface, and may change without compatibility guarantees.

### Security
- (Severity: Low) Replace undefined Windows-1252 bytes during byte-input decoding instead of raising `UnicodeDecodeError`. Previously, untrusted byte input containing values such as `0x81` could crash parsing before sanitization.
- (Severity: Low) Reject ambiguous comma or semicolon delimiters inside allowlisted meta-refresh URL targets. Previously, custom policies that allowed `<meta http-equiv="refresh" content="...">` could preserve refresh values with extra delimiter text after a validated URL.
- (Severity: Low) Validate `srcset` descriptors while sanitizing URL candidates. Previously, descriptor text after an allowed `srcset` URL was preserved without checking that it was a valid width or density descriptor.
- (Severity: Low) Harden documentation search result rendering by escaping result titles and restricting indexed result links to same-origin documentation HTML pages. Previously, titles derived from same-origin documentation pages were inserted through `innerHTML` without escaping, and generated result links trusted any `.html` href discovered in the docs index.

## [1.23.0] - 2026-05-24

### Security
- (Severity: Low) Treat SVG `set`/`animate` values as URL-function-bearing when they target SVG presentation attributes such as `fill`, `stroke`, and `filter`. Previously, custom SVG policies could allow an animation element whose `attributeName="fill"` and `to`/`values` payload introduced an unchecked `url(...)` resource after sanitization.
- (Severity: Low) Treat SVG `set`/`animate` value attributes as URL-bearing when they target URL attributes such as `href`. Previously, custom SVG policies could allow an animation element whose `attributeName="href"` and `to`/`values` payload changed a sanitized URL into an unsafe target without `UrlPolicy` validation.
- (Severity: Low) Treat MathML `altimg` and `cdgroup` attributes as URL-bearing attributes that require explicit `UrlPolicy` rules. Previously, custom MathML policies could allow fallback-image and content-dictionary group URIs as ordinary text and preserve external or script-like targets without URL validation.
- (Severity: Low) Reject ambiguous `UrlProxy.url` values with fragments or pre-existing proxy query parameters. Previously, proxy mode could produce rewritten URLs such as `/proxy?url=attacker&url=validated`, leaving proxy handlers that read the first parameter with an unsafe target.
- (Severity: Low) Reject noncanonical URL hosts when host allowlists are enabled, including percent-encoded host labels, non-ASCII host text, and legacy numeric IPv4 forms. Previously, values such as `https://%65xample.com/x` or `https://2130706433/x` could be allowlisted under Python's raw hostname while browsers navigate to a different canonical host.
- (Severity: Low) Reject whitespace inside URL authorities when host allowlists are enabled. Previously, host checks normalized whitespace before parsing, so malformed values such as `https://tru sted.example/x` could pass an `allowed_hosts={"trusted.example"}` rule.
- (Severity: Low) Reject malformed URL ports when host allowlists are enabled. Previously, a URL such as `https://trusted.example:bad/x` could pass an `allowed_hosts={"trusted.example"}` check because Python exposed the hostname before the port was validated.
- (Severity: Low) Treat `http:`/`https:` URL values without `//` as base-dependent special-scheme URLs for relative-URL policy checks. Previously, values such as `https:example/x` could bypass `UrlRule(allow_relative=False)` because they were treated as absolute solely by scheme.
- (Severity: Low) Strip invisible Unicode from sanitizer `url_filter` rewrites before URL validation. Previously, filter-produced scheme-obfuscated values could bypass the same invisible-Unicode hardening applied to parsed input.
- (Severity: Low) Strip invisible Unicode before validating URLs in `JustHTML.clean_url_value()` and `clean_url_in_js_string()`. Previously, these helpers could accept scheme-obfuscated values that the sanitizer path would reject.
- (Severity: Low) Require explicit `UrlPolicy` rules for allowlisted meta-refresh `content` values. Previously, a custom policy that allowlisted `<meta http-equiv="refresh" content="...">` without a `("meta", "content")` URL rule could preserve unchecked refresh targets.
- (Severity: Low) Reject active or ambiguous `UrlProxy.url` values in sanitizer URL proxy mode. Previously, a misconfigured proxy base such as `javascript:alert(1)` or `https:proxy` could rewrite an otherwise validated safe URL into an active or base-dependent `href`/`src` value in sanitized output.
- (Severity: Low) Harden fragment parsing of malformed nested `<template>` content against uncaught tree-builder exceptions. Previously, inputs such as `<template></script><template>` could leave a placeholder on the open-elements stack and crash parsing before sanitization, causing denial of service for applications that parse untrusted fragments.
- (Severity: Moderate) Harden `to_markdown()` inline code generation against adjacent code-span delimiter merging. Previously, empty neighboring `<code>` elements could combine with a following or preceding code span and expose sanitized code text as raw HTML/Markdown in compliant renderers.
- (Severity: Moderate) Harden `to_markdown()` inline formatting around block content. Previously, malformed inputs that placed `<pre>` inside inline formatting could emit `*` or `**` before a fenced code block, preventing the fence from being recognized and exposing sanitized code text as raw HTML/Markdown in compliant renderers.
- (Severity: Moderate) Harden `to_markdown()` block-container spacing so malformed nested `<code>` content cannot merge adjacent code spans and expose sanitized text as raw HTML/Markdown in compliant renderers.

## [1.22.0] - 2026-05-22

### Security
- (Severity: Moderate) Harden `to_markdown()` inline code-span generation against blank-line breakout. Previously, sanitized text inside `<code>` or linked `<pre>` elements could contain a blank line that ended the inline Markdown paragraph and exposed following text as raw HTML/Markdown in compliant renderers.
- (Severity: Low) Validate the browser-parsed target URL for quoted allowlisted meta-refresh `content` values. Previously, a refresh target such as `url='https://evil.example/x'` could be treated as a relative URL by JustHTML while browsers strip the quotes before navigation, bypassing host-restricted explicit `UrlPolicy` rules when relative URLs were allowed.
- (Severity: Low) Apply explicit `UrlPolicy` rules for allowlisted meta-refresh `content` values. Previously, policies that configured `("meta", "content")` as a URL sink still preserved untrusted refresh targets because the redirect URL was embedded inside the attribute value instead of being validated.
- (Severity: Low) Treat CSS-wide ambient-value keywords such as `inherit`, `revert`, `revert-layer`, and `unset` as unsafe in inline styles, SVG presentation attributes, and preserved `<style>` blocks. Previously, custom policies that allowed image-valued CSS properties or SVG URL-function presentation attributes could preserve declarations that resolve to URL-bearing values supplied by surrounding page CSS, bypassing per-declaration URL validation.
- (Severity: Low) Treat MathML `definitionURL` attributes as URL-bearing attributes that require explicit `UrlPolicy` rules. Previously, custom foreign-content policies could allow `definitionURL` as ordinary text and preserve external-definition URIs without URL validation.
- (Severity: Low) Treat SVG/XML `xml:base` attributes as URL-bearing attributes that require explicit `UrlPolicy` rules. Previously, custom foreign-content policies could allow `xml:base` as ordinary text and let it change the base URL used by accepted descendant relative URLs without URL validation.
- (Severity: Low) Treat SVG `xlink:href` attributes as URL-bearing attributes that require explicit `UrlPolicy` rules. Previously, custom foreign-content policies could allow `xlink:href` as ordinary text and preserve browser-fetching URLs without URL validation.
- (Severity: Low) Treat CSS `src(...)` references as unsafe in inline styles and preserved `<style>` blocks. Previously, custom policies that allowed image-valued CSS properties could preserve URL-bearing `src(...)` values that bypassed per-declaration URL validation.

## [1.21.0] - 2026-05-15

### Changed
- Allow the public `AllowStyleAttrs(...)` transform to receive a `url_policy` so custom transform pipelines can opt in to the same CSS `url(...)` validation used by sanitizer policies.
- Preserve explicitly allowlisted foreign-content tags when `drop_foreign_namespaces=False`, instead of silently removing selected SVG and MathML tags after the allowlist check.
- Preserve explicitly allowlisted attributes instead of silently removing selected browser-sensitive attributes after the allowlist check.

### Security
- (Severity: Low) Percent-encode `UrlProxy.param` names when rewriting URLs through a sanitizer proxy. Previously, custom proxy parameter names containing query separators could inject additional proxy query parameters into sanitized output.
- (Severity: Low) Treat SVG `marker` presentation attributes as URL-function sinks. Previously, custom foreign-content policies could preserve external marker references without URL validation.
- (Severity: Low) Treat legacy image attributes `dynsrc`, `lowsrc`, and `icon` as URL-bearing attributes that require explicit `UrlPolicy` rules. Previously, custom policies could allow these attributes as ordinary text attributes and preserve browser-fetching URLs without URL validation.
- (Severity: Low) Apply sanitizer URL rules to allowed inline CSS `url(...)` declarations during `JustHTML(..., policy=...)` sanitization. Previously, the helper path could validate CSS URLs, but the constructor-time sanitizer transform did not pass the policy through and dropped those declarations instead of enforcing the configured URL rule.
- (Severity: Low) Treat CSS `var(...)` references as unsafe in inline styles and preserved `<style>` blocks. Previously, custom policies that allowed CSS properties such as `background-image` could preserve variable indirection that resolves to a URL at render time, bypassing per-declaration URL validation.
- (Severity: Low) Treat CSS `image(...)` references as unsafe in inline styles and preserved `<style>` blocks. Previously, custom policies that allowed image-valued CSS properties could preserve string-backed image URLs that bypassed per-declaration URL validation.
- (Severity: Low) Treat URL-bearing `<param name="...">` values such as `movie`, `src`, `url`, `href`, and `data` as URL sinks that require explicit `UrlPolicy` rules. Previously, custom policies could allow `<param name="movie" value="...">` as ordinary text and preserve plugin/resource URLs without URL validation.
- (Severity: Low) Treat SVG `color-profile` IRIs as URL-bearing attributes that require explicit `UrlPolicy` rules. Previously, custom foreign-content policies could preserve external ICC profile references without URL validation.
- (Severity: Low) Treat SVG `shape-inside` and `shape-outside` presentation attributes as URL-function sinks. Previously, custom foreign-content policies could preserve external shape references without URL validation.

## [1.20.0] - 2026-05-14

### Changed
- Improve public type hints for DOM query, serialization, sanitization, and streaming APIs so editor autocomplete and downstream type checking see concrete JustHTML node and event types instead of broad `Any` values.

### Security
- (Severity: Low) Treat legacy browser URL attributes such as `archive`, `codebase`, `longdesc`, `manifest`, `profile`, and `usemap` as URL-bearing attributes that require explicit `UrlPolicy` rules. Previously, custom policies could allow these attributes as ordinary text attributes and preserve browser-fetching URLs without URL validation.
- (Severity: Low) Report dropped comments and doctypes through the sanitizer policy's `unsafe_handling` mode. Previously, collect- and raise-mode policies stripped these nodes silently instead of recording or raising security findings.
- (Severity: Low) Harden programmatic template DOM mutation against cycles through `template.template_content`. Previously, appending a template into its own template content could make operations such as deep cloning or HTML serialization loop indefinitely.
- (Severity: Low) Prevent stale collected sanitizer findings from leaking across repeated `sanitize(...)` and `sanitize_dom(...)` calls when a collect-mode policy object is reused.
- (Severity: Moderate) Apply the constructor `policy` to nested explicit `Sanitize()` transforms inside `Stage(...)`, and treat staged `Sanitize()` transforms as the documented sanitization point. Previously, `JustHTML(..., policy=custom, sanitize=False, transforms=[Stage([Sanitize()])])` fell back to the default policy and could preserve content outside the caller's custom allowlist.
- (Severity: Moderate) Apply the constructor `policy` to explicit `Sanitize()` transforms that omit their own policy. Previously, `JustHTML(..., policy=custom, transforms=[Sanitize()])` fell back to the default policy and could preserve tags, attributes, or URLs outside the caller's custom allowlist.
- (Severity: Low) Prevent stale collected sanitizer findings from leaking into later `JustHTML(..., transforms=[Sanitize(policy=...)], collect_errors=True)` results when a collect-mode policy object is reused.

## [1.19.0] - 2026-05-09

### Security
- (Severity: Moderate) Honor `UrlPolicy.default_handling` for URL rules that do not set `UrlRule.handling`. Previously, policies that set `default_handling="strip"` or `"proxy"` could still keep validated URLs as live links unless every rule also set its own handling.
- (Severity: Low) Harden URL sanitization against control characters in otherwise allowed URLs. Previously, values such as `https://example.com/a&#10;b` could pass validation and serialize with the embedded control character preserved.

## [1.18.0] - 2026-05-04

### Security
- (Severity: Low) Allow applications to tune selector hardening limits through `SanitizationPolicy(selector_limits=...)`. This provides an explicit escape hatch for trusted real-world sanitization pipelines that need larger selector or matching budgets than the conservative defaults.
- (Severity: Low) Generalize selector denial-of-service hardening with shared selector limits, per-query matcher state, match-operation and string-byte budgets, and structural parse caps. This covers oversized selectors, selector lists, compound selectors, complex selector chains, deep functional pseudo-classes such as nested `:not(...)`, and very large attribute/text values.
- (Severity: Low) Harden selector matching hot paths against repeated work across large documents. Selectors now cache or precompute ancestor, sibling, positional, attribute-token, text-content, `:not(...)`, `:empty`, and `:nth-child(...)` state so attacker-controlled selectors cannot repeatedly rescan the same tree, sibling list, attribute value, or descendant text for each candidate node.
- (Severity: Low) Harden selector traversal against malformed programmatic DOM graphs. Query and matching paths now handle cyclic/shared child graphs, cyclic parent chains, and cyclic `:contains(...)` text traversal without infinite loops or duplicate matches.
- (Severity: Low) Ensure all selector entry points enforce the same hardening boundaries. Public parsing, `query(...)`, tag-only query fast paths, transform selector compilation, and sanitization transform matching now consistently apply selector length, parse-depth, structure, operation, and byte budgets.
- (Severity: Low) Harden linkification against denial-of-service from punctuation-heavy input and URLs ending in long runs of unmatched closing brackets. Previously, these inputs could trigger repeated rescanning and consume disproportionate CPU.

## [1.17.0] - 2026-04-19

### Security
- (Severity: Moderate) Harden custom foreign-namespace policies against active HTML integration points in SVG and MathML. Previously, preserved integration points such as `<foreignObject>`, `<annotation-xml encoding="text/html">`, SVG `<title>`/`<desc>`, and MathML text integration points could keep or host active HTML descendants such as `<script>` when the sanitized output was rendered.
- (Severity: Moderate) Harden constructor-time and transform-driven sanitization against preserved `<style>` rawtext bypasses. Previously, `JustHTML(..., sanitize=True)` and explicit public `Sanitize(...)` transforms could preserve resource-loading CSS such as `@import` or `background-image:url(...)` in allowlisted `<style>` blocks from HTML string input, even though `sanitize()` and `sanitize_dom()` correctly stripped the same content.
- (Severity: Low) Harden the low-level terminal `Sanitize(...)` transform execution path against mutation XSS in custom foreign-namespace policies. Previously, a direct terminal sanitize pass in the transform runtime could sanitize MathML/SVG content into output that looked inert in memory but became active HTML, such as `<img onerror>`, after a later HTML reparse.
- (Severity: Low) Harden HTML comment serialization against additional breakout payloads from programmatic `Comment(...)` nodes. Previously, comment data beginning with invalid states such as `>` or `->` could serialize into an empty HTML comment followed by live markup like injected `<img onerror>`.
- (Severity: Moderate) Harden custom foreign-namespace policies against SVG `filter="url(...)"` fetches. Previously, preserved `filter` presentation attributes could contain external `url(...)` references that bypassed URL sanitization and triggered browser fetches.
- (Severity: Moderate) Harden `sanitize()` and `sanitize_dom()` against mutation XSS in custom foreign-namespace policies. Previously, crafted MathML/SVG parser-differential payloads could sanitize into output that looked inert in memory but became active HTML, such as `<img onerror>`, after a later HTML reparse.
- (Severity: Low) Harden HTML serialization against rawtext breakout injection from programmatic `script` and `style` nodes. Previously, text such as `</style><img ...>` or `</script><img ...>` could serialize into active markup through `to_html()` and downstream `to_markdown(html_passthrough=True)`.
- (Severity: Low) Harden compiled sanitize-pipeline caching against cache mutation. Previously, once a policy’s compiled sanitizer had been warmed, mutating the cached transform list in place could weaken later `sanitize()`, `sanitize_dom()`, and `JustHTML(..., sanitize=True)` calls, including on the exported default policies.
- (Severity: Low) Harden the programmatic DOM APIs against cycle creation. Previously, creating parent/child cycles with `append_child()`, `insert_before()`, or `replace_child()` could make operations such as `to_html()` and `sanitize_dom()` loop indefinitely on attacker-controlled node graphs.

## [1.16.0] - 2026-04-12

### Security
- (Severity: Low) Harden sanitization policy reuse against nested-state mutation. Previously, mutating nested policy state such as `allowed_attributes` or `url_policy.allow_rules` could leave stale compiled sanitizers active in `sanitize()`, `sanitize_dom()`, and `JustHTML(..., sanitize=True)`, and mutating exported defaults such as `DEFAULT_POLICY.url_policy.allow_rules[("a", "href")].allowed_schemes` could weaken later default sanitization process-wide.
- (Severity: Moderate) Harden `sanitize_dom()` and `sanitize()` for programmatic DOM trees with mixed-case dangerous tag names. Previously, nodes such as `ScRiPt` or `Style` could miss the `drop_content_tags` policy in the in-memory sanitization path and incorrectly preserve their children.
- (Severity: Low) Normalize `SanitizationPolicy.drop_content_tags` to lowercase. Previously, custom policies using values such as `{"SCRIPT"}` could silently fail to drop dangerous subtrees in the in-memory sanitization APIs.
- (Severity: Low) Harden doctype serialization against programmatic doctype-name injection. Previously, a crafted `doctype(...)` or manual `!doctype` node name such as `html><img ...>` could serialize into active markup before the document body.
- (Severity: Moderate) Harden custom foreign-namespace policies against SVG animation-based URL mutation. Previously, preserved SVG animation elements such as `<set>` or `<animate>` could mutate already-sanitized attributes like `image[href]` after sanitization and trigger remote requests that bypassed the configured URL rules.
- (Severity: Moderate) Harden custom foreign-namespace policies against SVG `url(...)` presentation-attribute fetches. Previously, preserved attributes such as `fill`, `clip-path`, `mask`, `marker-start`, and `cursor` could contain external `url(...)` references that bypassed URL sanitization and triggered browser fetches.
- (Severity: Moderate) Harden rawtext sanitization against mixed-case programmatic `style` and `script` tag names. Previously, custom policies that preserved mixed-case nodes such as `StYlE` could bypass the rawtext hardening pass and keep active stylesheet content such as remote `@import` rules.
- (Severity: Moderate) Harden sanitization against programmatic DOM namespace confusion for `svg` and `math` subtrees. Previously, nodes constructed with `namespace=\"html\"` but serialized as `<svg>...</svg>` could bypass foreign-content checks in `sanitize()` and `sanitize_dom()`, allowing active SVG features such as `url(...)` presentation attributes or animation-based attribute mutation to survive.

## [1.15.0] - 2026-04-09

### Security
- (Severity: Low) Harden HTML comment serialization against comment-breakout injection. Previously, programmatic `Comment(...)` nodes or transform-produced comment data containing sequences like `-->` could serialize into active HTML such as injected `<img onerror>`.
- (Severity: Low) Harden HTML serialization and the builder against unsafe programmatic element and attribute names. Previously, direct `Node(...)` usage, transform-produced attrs, or `builder.element(...)` calls could emit attacker-controlled markup such as injected `<img onerror>` by including syntax-breaking characters in a tag or attribute name.
- (Severity: Moderate) Harden `JustHTML.clean_url_value(...)` and `clean_url_in_js_string(...)` against HTML character reference smuggling such as `javascript&#58...`, which could bypass URL scheme validation and become an active `javascript:` URL after HTML attribute parsing.
- (Severity: Low) Harden URL sanitization against browser backslash normalization. Previously, “relative” URLs such as `\\evil.example/x` or `/\\evil.example/x` could survive sanitization and be interpreted by browsers as remote network requests, bypassing relative-only URL rules such as the default `img[src]` policy.
- (Severity: Low) Harden URL sanitization and `clean_url_value(...)` against malformed bracketed hosts when `allowed_hosts` is enabled. Previously, inputs such as `https://[evil.example]/x` could raise `ValueError` from Python’s URL parser and crash sanitization instead of being rejected.
- (Severity: Low) Harden `to_markdown(html_passthrough=True)` for sanitized `<textarea>` content. Previously, attacker-controlled `</textarea>` sequences could survive sanitization as text, then break out during Markdown HTML passthrough and turn into active HTML when the Markdown output was reparsed or rendered.
- (Severity: Low) Harden `a[ping]` sanitization. Previously, `ping` was treated as a single URL even though browsers interpret it as a space-separated list of URLs, so a custom policy could allow a trusted first endpoint while unintentionally preserving additional attacker-controlled ping URLs.
- (Severity: Low) Harden preserved `<style>` blocks in custom policies. Previously, JustHTML only neutralized HTML parser breakouts inside allowed `<style>` elements; resource-loading CSS such as `@import`, `url(...)`, `image-set(...)`, and legacy binding/filter constructs could still survive unchanged.
- (Severity: Low) Harden preserved `<meta http-equiv=\"refresh\">` tags in custom policies. Previously, the `content` attribute was treated as inert text even though browsers interpret it as a client-side redirect instruction, so refresh targets could survive without any URL policy.
- (Severity: Low) Harden `link[imagesrcset]` sanitization in custom policies. Previously, `imagesrcset` was not treated as URL-bearing at all, so `<link rel="preload" as="image">` could preserve attacker-controlled remote image candidates without any URL validation.
- (Severity: Low) Harden `attributionsrc` sanitization in custom policies. Previously, `attributionsrc` was not treated as URL-bearing at all, so elements such as `<img>` could preserve attacker-controlled attribution-reporting endpoints and trigger extra browser requests without any URL validation.
- (Severity: Low) Harden security-related attribute transforms against mixed-case attribute names in custom pipelines. Previously, transforms such as `DropAttrs(...)`, `DropUrlAttrs(...)`, `AllowStyleAttrs(...)`, and `MergeAttrs(...)` could miss or mis-handle `OnClick`, `SrcDoc`, `Href`, `Style`, `Rel`, and similar mixed-case variants unless an earlier step had already normalized names to lowercase.
- (Severity: Low) Harden preserved `<base href>` tags in custom policies. Previously, a kept `<base href="...">` could rewrite how later relative URLs resolved in the browser, bypassing per-attribute relative-only URL rules such as `img[src]`.

## [1.14.0] - 2026-04-05

### Security
- (Severity: Moderate) Harden constructor-time sanitization against mutation XSS in custom policies that preserve foreign namespaces such as MathML or SVG. Previously, crafted markup could sanitize into output that looked safe but became active HTML when reparsed by a browser or downstream parser.

## [1.13.0] - 2026-03-21

### Security
- (Severity: High): Harden fenced code generation in `to_markdown()` by choosing backtick delimiters longer than any run inside `<pre>` content, preventing attacker-controlled backticks from breaking out of code blocks and exposing raw HTML to downstream Markdown renderers.
- (Severity: Low): Treat text that starts at the beginning of a rendered Markdown line as text, not block syntax, by escaping line-leading headings, blockquotes, list markers, thematic breaks, setext underlines, and fenced-code delimiters from untrusted HTML content.

## [1.12.0] - 2026-03-17

### Security
- (Severity: High) Markdown output now HTML-escapes text-node content before applying Markdown escaping, preventing attacker-controlled text such as `<script>` from turning into raw HTML when `to_markdown()` output is rendered.
- (Severity: Moderate) Sanitization now hardens `script` and `style` raw-text content by neutralizing embedded closing-tag sequences and dropping non-text children, preventing sanitized DOM trees from serializing into breakout HTML.

## [1.11.0] - 2026-03-15

### Added
- Sanitization: Add `SanitizationPolicy.strip_invisible_unicode` to strip invisible Unicode used for obfuscation from text and attribute values before other sanitizer checks run.

### Changed
- Sanitization: `strip_invisible_unicode` is enabled by default and covers variation selectors, zero-width/bidi controls, and private-use characters.

### Security
- (Severity: Low) Harden sanitization against invisible-Unicode obfuscation in text, attributes, and URL-like values such as disguised `javascript:` schemes.

## [1.10.0] - 2026-03-15

### Security
- (Severity: Low) Harden JustHTML against denial-of-service from attacker-controlled deeply nested HTML. Parsing post-processing, deep cloning, pretty HTML serialization, and Markdown rendering now use iterative traversal instead of recursion, preventing `RecursionError` crashes on pathological nesting.

## [1.9.1] - 2026-03-10

### Fixed
- Serialization: Preserve literal text inside `script` and `style` elements during HTML serialization so round-trips do not turn raw text content like `>` or `&` into entity text.

## [1.9.0] - 2026-03-08

### Added
- Builder: Add `justhtml.builder` with explicit `element()`, `text()`, `comment()`, and `doctype()` factories for programmatic HTML construction.
- Parser: Allow `JustHTML(...)` to accept built nodes directly and normalize them through the existing HTML5 parser.
- Docs: Add a dedicated [Building HTML](docs/building.md) guide and expand the API/README documentation around programmatic HTML generation.

### Changed
- Sanitization: Preserve doctypes by default in document mode.
- Sanitization: Add `<caption>` to the default allowed tag set.
- Typing: Normalize `SanitizationPolicy.allowed_tags` to `frozenset[str]`, improving type safety when composing policies.

### Fixed
- Builder & Serialization: Preserve arbitrary doctype names and identifiers across build/serialize/parse round-trips.
- Builder: Reject unsupported namespaces up front; builder namespaces are limited to HTML, SVG, and MathML.

## [1.8.0] - 2026-03-05

### Added
- CLI: Add `--strict` flag to fail with exit code 2 and print an error message on any parse error.

## [1.7.0] - 2026-02-08

### Added
- Selectors: Add `query_one()` on `JustHTML` and `Node` for retrieving the first match (or `None`).

### Fixed
- Packaging: Include `py.typed` in wheels for PEP 561 type hinting support.

### Changed
- Performance: ~9% faster `JustHTML(...).to_html(pretty=False)` than 1.6.0 on the `web100k` `justhtml_to_html` benchmark (200 files x 3 iterations): 7.244s -> 6.571s (median).
- Performance: Multiple internal speedups in serializer, tokenizer, tree builder, and transforms for lower per-document overhead.

### Docs
- Expand API and selector documentation (including performance notes).

## [1.6.0] - 2026-02-06

### Added
- Text extraction: Add `separator_blocks_only` to `to_text()` (and CLI `--separator-blocks-only`) to only apply `separator` between block-level elements.

### Changed
- Transforms: Improve performance of URL attribute handling and comment sanitization when applying DOM transforms.

## [1.5.0] - 2026-02-02

### Added
- Serialization & Sanitization: Introduce additional serialization contexts, and update docs to talk about the importance of putting your sanitized content in the right context (see [docs/sanitization.md](docs/sanitization.md)).

### Changed
- Sanitization: Switch the sanitizer pipeline to be built up entirely of basic transform blocks (see [docs/transforms.md](docs/transforms.md)).

### Changed
- Tokenizer: Add fast-path handling for tag names and attribute parsing to reduce overhead in common cases.
- Sanitization: Speed up URL normalization and scheme validation while preserving policy semantics (see [docs/url-cleaning.md](docs/url-cleaning.md)).
- Transforms: Optimize sanitizer transform dispatch and attribute rewrite hot paths for lower per-node overhead (see [docs/transforms.md](docs/transforms.md)).

## [1.4.0] - 2026-01-29

### Changed
- Serializer: Always escape `<` and `>` in attribute values (quoted values) and escape `<` in unquoted values for spec-compliant output. This follows a [whatwg html specification and browser change](https://github.com/whatwg/html/issues/6235) not yet in the html5lib test suite.

## [1.3.0] - 2026-01-28

### Added
- Parser: Add `scripting_enabled` option to `JustHTML(...)` for HTML5 scripting flag control (affects `<noscript>` handling).

### Changed
- Sanitization: Default URL handling now strips URL-like attributes unless explicitly allowed by `UrlPolicy` (see [URL Cleaning](docs/url-cleaning.md)).

### Security
- (Severity: Low) JustHTML's parsing used "scripting disabled" mode which opened the door for [differential parsing (mXSS)](https://www.sonarsource.com/blog/mxss-the-vulnerability-hiding-in-your-code/) attacks. In "scripting disabled" mode `<noscript>` tags could be handled differently in the sanitizer compared to when being parsed by browsers with scripting enabled. This could be used to bypass the allowed_tags sanitizer. **Fortunately, the serializer escaped `<` and `>` in style tags, with contained the attack vector completely**.

  Example from justhtml==1.2.0:

  ```python
  from justhtml import JustHTML, SanitizationPolicy, UrlPolicy, UrlRule
  xss = '<noscript><style></noscript><img src=x onerror="alert(1)">'
  JustHTML(xss, fragment=True, policy=SanitizationPolicy(
    allowed_tags=["noscript", "style"],
    allowed_attributes={},
  )).to_html()
  # => <noscript>\n  <style>&lt;/noscript&gt;&lt;img src=x onerror="alert(1)"&gt;</style>\n</noscript>
  ```

  Example from justhtml==1.3.0. Note how the img tag is removed by the sanitizer.

  ```python
  from justhtml import JustHTML, SanitizationPolicy, UrlPolicy, UrlRule
  xss = '<noscript><style></noscript><img src=x onerror="alert(1)">'
  JustHTML(xss, fragment=True, policy=SanitizationPolicy(
    allowed_tags=["noscript", "style"],
    allowed_attributes={},
  )).to_html()
  # => <noscript>&lt;style&gt;</noscript>
  ```

## [1.2.0] - 2026-01-26

### Added
- Selectors: Add `:comment` pseudo-class for selecting HTML comment nodes.
- Transforms: Add `Escape(selector)` (escape an element’s tags as text while hoisting its children).
- CLI: Add `--cleanup` option to remove unhelpful output artifacts (empty links, images, and empty tags).
- Docs: Add “Learn by examples” migration page and JustHTML agent usage notes (`llms.txt`).

### Fixed
- CSS sanitization: Make it possible to allow url:s in inline styles.

### Changed
- Public API: Export all transforms from `justhtml` so they’re available via `from justhtml import ...`.

## [1.1.0] - 2026-01-24

### Added
- Docs: Add search to the documentation site.

### Fixed
- `SanitizationPolicy` now validates and normalizes `allowed_tags` / `allowed_attributes` to prevent silent misconfiguration (for example accidentally passing a string).

### Changed
- Prefer `sanitize=` over `safe=` on `JustHTML(...)` (`safe` remains as a backwards-compatible alias).

## [1.0.0] - 2026-01-21

### Changed
- Declare JustHTML stable: the public API is now considered 1.0, and breaking changes will follow SemVer.

## [0.40.0] - 2026-01-19

### Added
- Add `html_passthrough` option to `to_markdown()` to preserve raw HTML (for example `<script>`, `<style>`, and `<textarea>`) instead of dropping it by default.

### Fixed
- Playground cleanup now runs against the sanitized tree when `safe=True`, so cleanup rules also apply after unsafe URLs are stripped.

### Changed
- Playground: rename “Prune empty” to “Cleanup” and clarify behavior via tooltip.

### Docs
- Clarify transform ordering around `safe=True` and when `Sanitize(...)` runs relative to custom transforms.

## [0.39.0] - 2026-01-18
### Added
- Expand sanitize escape-mode fixtures to cover malformed markup edge cases (EOF tag fragments, bogus end tags, markup declarations).
- Add `sanitize_dom(...)` helper to re-sanitize a mutated DOM tree.

### Changed
- Rename the TokenizerOpts flag for emitting malformed markup as text to `emit_bogus_markup_as_text` (was `emit_eof_tag_as_text`).
- BREAKING: Rename DOM node classes to DOM-style names (`Node`, `Element`, `Text`, `Template`, `Comment`, `Document`, `DocumentFragment`).

## [0.38.0] - 2026-01-18
### Fixed
- Escape-mode sanitization now preserves malformed tag-like text across more tokenizer states (end tags, markup declarations, and EOF-in-tag paths) instead of dropping tail content.

## [0.37.0] - 2026-01-18
### Added
- Speed up sanitization with a fused transform and optimized regex matching. Despite these improvements, the switch from imperative style sanitization to one based on transforms is 20% slower. We believe it's worth it because of the improved reviewability of the code.

### Changed
- BREAKING: Sanitization now happens during parsing/construction instead of at serialization time. The the `safe` and `policy` keywords move from to_html to the JustHTML constructor. Before: `JustHTML(...).to_html(safe=..., policy=...)`, After: `JustHTML(safe=..., policy=...).to_html()`.

### Docs
- Update documentation to reflect sanitize-at-construction behavior.
- Add CLI documentation for `--allow-tags`.
- Add a transforms example and refresh performance benchmark snippet in README.
- Clarify lxml sanitization guidance in README.

## [0.36.0] - 2026-01-17
### Added
- Sanitization is now fully constructed from a set of transforms instead of imperative code. This makes the code reviewable in a way not seen in other libraries. See [Sanitization](docs/sanitization.md) for details.
- Add `Decide(...)`, `EditDocument(...)`, and `RewriteAttrs(...)` transforms for policy-driven editing.
- Add `SanitizationPolicy.disallowed_tag_handling` with modes: `"unwrap"` (default), `"escape"`, and `"drop"`. Escape mode mirrors bleach's strip=False behaviour which was the last missing incompatibility.
- Add `justhtml.transforms.emit_error(...)` to emit `ParseError`s from inside transform callbacks.

### Changed
- BREAKING: Unify transform hook parameters: all transforms now support both `callback=` (node hook) and `report=` (message hook). Transforms that take a primary callable now use `func` for that callable (e.g. `Edit`, `EditAttrs`, `EditDocument`, `Decide`).
- BREAKING: Removed `SanitizationPolicy.strip_disallowed_tags`, which was undocumented. Use `disallowed_tag_handling="unwrap"` to drop tags but keep/sanitize children, or `disallowed_tag_handling="escape"` to escape disallowed tags.

### Docs
- Clarify sanitization and disallowed-tag handling, including Bleach `strip=` migration guidance.

## [0.35.0] - 2026-01-11
### Added
- Add `Stage([...])` to make transform pass boundaries explicit. Stages can be nested and are flattened; if any Stage exists at the top level, surrounding top-level transforms are automatically grouped into implicit stages.

### Changed
- Transform pipelines now preserve strict left-to-right ordering semantics within a stage (no transform-type “magic ordering”).

### Docs
- Refine transform documentation around stages and multi-pass semantics (see [Transforms](docs/transforms.md)).

## [0.34.0] - 2026-01-10
### Changed
- `Sanitize(...)` can now be used inline anywhere in a transform pipeline (it is no longer required to be last).
- Pretty-printing is more readable for Wikipedia-like markup:
  - mixed inline text + block children (e.g. `ul`) no longer loses indentation
  - “inline runs” are split into separate lines when the input contains formatting whitespace between siblings

## [0.33.0] - 2026-01-10
### Added
- Add `CollapseWhitespace(...)` transform (html5lib-style whitespace collapsing) (see [Transforms](docs/transforms.md)).

### Changed
- Unify the default “whitespace-preserving elements” across pretty-printing and text transforms; whitespace is now consistently preserved inside `pre`, `code`, `textarea`, `script`, and `style`.
- `Linkify(...)` now skips `textarea` by default (in addition to `a`, `pre`, `code`, `script`, and `style`).
- `Sanitize(...)` must still be last, except it may be followed by cleanup transforms like `PruneEmpty(...)` and `CollapseWhitespace(...)`.

### Docs
- Expand `Drop(...)` examples (see [Transforms](docs/transforms.md)).
- Document Bleach/html5lib whitespace filter migration to `CollapseWhitespace(...)` (see [Migrating from Bleach](docs/bleach-migration.md)).

## [0.32.0] - 2026-01-10
### Added
- Add constructor-time DOM transforms via `JustHTML(..., transforms=[...])` (see [Transforms](docs/transforms.md)).
- Add `Linkify(...)` transform for wrapping detected URLs/emails in `<a>` tags (see [Linkify](docs/linkify.md)).
- Add `Sanitize(...)` transform to sanitize the **in-memory DOM tree** (must be last) (see [HTML Cleaning](docs/html-cleaning.md) and [Transforms](docs/transforms.md)). Note that this does **not** replace the sanitization happening on serilization; that's still there.

### Changed
- BREAKING: Remove the public `sanitize(...)` function. If you need a sanitized DOM tree, use `Sanitize(...)` as the last transform; safe-by-default output sanitization remains available via `safe=True` serialization (see [HTML Cleaning](docs/html-cleaning.md)).
- Improve playground layout responsiveness and parse error display (see [Playground](https://emilstenstrom.github.io/justhtml/playground/)).

### Docs
- Add a migration guide for users coming from Bleach (see [Migrating from Bleach](docs/bleach-migration.md)).

## [0.31.0] - 2026-01-09
### Changed
- Add more type hints across tokenizer and tree builder internals (thanks @collinanderson).

## [0.30.0] - 2026-01-03
### Changed
- BREAKING: Rename URL sanitization API (see [URL Cleaning](docs/url-cleaning.md)):
  - `UrlPolicy.rules` -> `UrlPolicy.allow_rules`
  - `UrlPolicy.url_handling` -> `UrlPolicy.default_handling`
  - `UrlPolicy.allow_relative` -> `UrlPolicy.default_allow_relative`
  - `UrlRule.url_handling` -> `UrlRule.handling`
- BREAKING: URL allow rules now behave like an allowlist: if an attribute matches `UrlPolicy.allow_rules` and the URL validates, it is kept by default. To strip or proxy a specific attribute, set `UrlRule.handling="strip"` / `"proxy"` (see [URL Cleaning](docs/url-cleaning.md)).
- BREAKING: Proxying is still supported, but is now configured per attribute rule (`UrlRule.handling="proxy"`) instead of via a policy-wide default. Proxy mode requires a proxy to be configured either globally (`UrlPolicy.proxy`) or per rule (`UrlRule.proxy`) (see [URL Cleaning](docs/url-cleaning.md)).
- BREAKING: `UrlPolicy.default_handling` now defaults to `"strip"` (see [URL Cleaning](docs/url-cleaning.md)).

## [0.29.0] - 2026-01-03
### Changed
- Default policy change: `DEFAULT_POLICY` now blocks remote image loads by default (`img[src]` only allows relative URLs). Use a custom policy to allow `http(s)` images if you want them (see [URL Cleaning](docs/url-cleaning.md)).

## [0.28.0] - 2026-01-03
### Changed
- BREAKING: URL sanitization is now explicitly controlled by `UrlPolicy`/`UrlRule`. URL-like attributes (for example `href`, `src`, `srcset`) are dropped by default unless you provide an explicit `(tag, attr)` rule in `UrlPolicy.rules` (see [URL Cleaning](docs/url-cleaning.md)).
- BREAKING: Replace legacy “remote URL handling” configuration with `UrlPolicy(url_handling="allow"|"strip"|"proxy", allow_relative=...)` (see [URL Cleaning](docs/url-cleaning.md)).

### Added
- Add `UrlProxy` and URL rewriting via `UrlPolicy(url_handling="proxy")`.
- Add `srcset` parsing + sanitization using the same URL policy rules.
- Split sanitization docs into an overview plus deeper guides for HTML cleaning, URL cleaning, and unsafe handling (see [Sanitization](docs/sanitization.md)).

## [0.27.0] - 2026-01-03
### Added
- Add `unsafe_handling` mode to `SanitizationPolicy`, including an option to raise on all security findings.

### Changed
- Enhance sanitization policy behavior and error collection to support reporting security findings.
- Improve ordering of collected security errors by input position.
- Improve Playground parse error UI, including sanitizer security findings.

### Security
- (Severity: Low) Set explicit GitHub Actions workflow token permissions (`contents: read`) to address a CodeQL code scanning alert.

## [0.26.0] - 2026-01-02
### Added
- Add security policy (`SECURITY.md`) and update documentation to reference it.
### Changed
- Optimize whitespace collapsing and enhance attribute unquoting logic in serialization.
- Enhance `clone_node` method to support attribute overriding in `Node`.
- Normalize `rel` tokens in `SanitizationPolicy` for performance improvement.

## [0.25.0] - 2026-01-02
### Added
- Improve serialization speed by 5%.
- Introduce `CSS_PRESET_TEXT` for conservative inline styling and enhance sanitization policy validation.
### Changed
- Add benchmark for `justhtml parse` and `serialize --to-html` flag.

## [0.24.0] - 2026-01-01
### Security
- (Severity: Low) Fix inline CSS sanitization bypass where comments (`/**/`) inside `url()` could evade blacklisting of constructs that made external network calls. No XSS was possible. This required `style` attributes and URL-accepting properties to be allowlisted. No known exploits in the wild.
### Added
- Add [JustHTML Playground](https://emilstenstrom.github.io/justhtml/playground/) with HTML and Markdown support.
- Add optional node location tracking and usage examples in documentation.
### Fixed
- Update Pyodide installation code to use latest `justhtml` package version.
- Update Playground link to use correct file extension in documentation.
- Remove redundant label from Playground link in documentation.
- Add a migration guide for users coming from Bleach (see [Migrating from Bleach](docs/bleach-migration.md)).
### Changed
- Enhance README with code examples, documentation links, and improved clarity in usage and comparison sections.

## [0.23.0] - 2025-12-30
### Added
- Add support for running specific test suites with `--suite` option.
### Changed
- Update compliance scores and add browser engine agreement section in README.md.

## [0.22.0] - 2025-12-28
### Added
- Add CLI sanitization option and corresponding tests.
- Add sanitization options to text extraction methods and update documentation.
- Enhance Markdown link destination handling for safety and formatting.
- Add interactive release helper for version bumping and GitHub releases.

## [0.21.0] - 2025-12-28
### Changed
- Refactor sanitization policy and enhance Markdown conversion tests.

## [0.20.0] - 2025-12-28
### Added
- Enhance HTML serialization by collapsing whitespace and normalizing formatting in text nodes.
- Update README to clarify HTML5 compliance and security features.
### Changed
- Add line breaks for improved readability in README sections.
- Streamline README sections for clarity and consistency.
- Enhance README with additional context on correctness, sanitization, and CSS selector API.
- Add test harness for `justhtml` with tokenizer, serializer, and tree validation.

## [0.19.0] - 2025-12-28
### Added
- Enhance fragment context handling and improve template content checks.
- Enhance documentation examples with output formatting and add tests for code snippets.
- Document built-in HTML sanitizer with default policies and fragment support.
- Enhance URL sanitization to drop empty or control-only values and add corresponding tests.
- Add inline style sanitization with allowlist and enhance test coverage.
- Add proxy URL handling in URL rules and enhance test cases.
- Enhance serialization with new attribute handling and tests.
- Add HTML sanitization policy API and integrate sanitization in `to_html` function.
### Changed
- Remove unused attribute quoting function and simplify test assertions.
- Refactor serialization and sanitization logic; enhance test coverage.

## [0.18.0] - 2025-12-21
### Added
- Enhance selector parsing and add tests for new functionality.
- Enhance error handling for numeric and noncharacter references in tokenizer and entities.
- Make `--check-errors` also test errors in tokenizer tests.
- Enhance error handling in test results and reporting.
### Changed
- Update compliance scores and details in README and correctness documentation.
- Update copyright information in license file.

## [0.17.0] - 2025-12-21
### Added
- Enhance error handling for control characters in tokenizer and treebuilder.
### Changed
- Add detailed explanation of error locations in documentation.
- Enhance error handling and parsing logic in `justhtml`.
- Add copyright notice for html5ever project.

## [0.16.0] - 2025-12-18
### Added
- Enhance output handling with file writing and separator options.
- Add `--output` option for specifying file to write to.
### Fixed
- Update test summary to reflect correct number of passed tests.
### Changed
- Update dataset usage documentation with URL reference.
- Update dataset path handling and improve documentation.

## [0.15.0] - 2025-12-18
### Added
- Enhance pretty printing by skipping whitespace text nodes and comments.
### Changed
- Optimize position handling in tag and attribute parsing.
- Improve tokenizer and treebuilder handling of null characters and whitespace.

## [0.14.0] - 2025-12-17
### Added
- Add `--fragment` option for parsing HTML fragments without wrappers.

## [0.13.1] - 2025-12-17
### Fixed
- Preserve `<pre>` content in `--format html`.

## [0.13.0] - 2025-12-16
### Added
- Add support for `:contains()` pseudo-class and related tests.
- Enable manual triggering of the publish workflow.

## [0.12.0] - 2025-12-15
### Added
- CLI: preserve non-UTF-8 input by reading stdin as bytes when available.
- CLI: read file inputs as bytes to avoid decode failures on non-UTF-8.
- Add tests for CLI stdin handling with non-UTF-8 bytes.

### Fixed
- CI: skip mypy check in pre-commit step.

### Changed
- Update test summary for CLI/CI changes.

## [0.11.0] - 2025-12-15
### Added
- Add mypy hook for type checking in pre-commit configuration.
### Changed
- Refactor code for improved clarity and consistency; add tests for `Node` behavior.
- Add additional usage examples to documentation for parsing and text extraction.
- Update documentation to reflect test suite changes and improve clarity.
- Add command line interface documentation and update index.

## [0.10.0] - 2025-12-14
### Changed
- Refactor file reading to use `pathlib` for improved readability and consistency across documentation and CLI.
- Enhance CLI functionality and add comprehensive tests for `justhtml`.

## [0.9.0] - 2025-12-14
### Changed
- Add text extraction methods and documentation for `justhtml`.

## [0.8.0] - 2025-12-13
### Changed
- Add encoding support and tests for `justhtml`.
- Add symlink for html5lib-tests serializer in CI setup and documentation.

## [0.7.0] - 2025-12-13
### Changed
- Update documentation and tests for serializer improvements and HTML5 compliance.
- Revise fuzz testing section title.
- Update fuzz testing statistic in README.
- Add design proposal for optional HTML sanitizer in `justhtml`.
- Update test case counts in documentation to reflect current compliance status.
- Add `FragmentContext` support to `justhtml` and update documentation.

## [0.6.0] - 2025-12-08
### Fixed
- Parse `<noscript>` content in `<head>` as HTML when scripting is disabled.

### Changed
- Adjust test runner to skip script-on tests and add new `<noscript>` fixtures.
- Update correctness docs and test summary to reflect the new results.

### Docs
- Add acknowledgments section to README.md, crediting html5ever as the foundation for JustHTML.

## [0.5.2] - 2025-12-07
### Changed
- Add comprehensive documentation for `justhtml`, including API reference, correctness testing, error codes, CSS selectors, and streaming API usage.
- Remove `watch_tests.sh` script; eliminate unused test monitoring functionality.
- Remove unused `CharacterTokens` class and related references; clean up constants in tokenizer and constants files.
- Refactor attribute terminators in tokenizer; remove redundant patterns and simplify regex definitions.
- Optimize line tracking in tokenizer by pre-computing newline positions; replace manual line counting with binary search for improved performance.

## [0.5.1] - 2025-12-07
### Changed
- Enhance line counting in tokenizer for whitespace and attribute values; add tests for error collection.

## [0.5.0] - 2025-12-07
### Changed
- Enhance error handling in parser and tokenizer; implement strict mode with detailed error reporting and source highlighting.
- Refactor error handling in treebuilder and related classes.
- Add error checking option to `TestReporter` configuration.
- Enhance error handling in tokenizer and treebuilder; track token positions for improved error reporting.
- Implement error collection and strict mode in `justhtml` parser; add tests for error handling.
- Add node manipulation methods and text property to `Node`.

## [0.4.0] - 2025-12-06
### Changed
- Implement streaming API for efficient HTML parsing and add corresponding tests.
- Format `_rawtext_switch_tags` for improved readability.
- Add treebuilder utilities and update test for HTML conversion.
- Add `CONTRIBUTING.md` to outline development setup and contribution guidelines.
- Add Contributor Covenant Code of Conduct.

## [0.3.0] - 2025-12-02
### Changed
- Add `query` and `to_html` methods to `JustHTML` class; enhance README examples.

## [0.2.0] - 2025-12-02
### Changed
- Fix typos and improve clarity in README.md.
- Refactor code structure for improved readability and maintainability.
- Update HTML5 compliance status for html5lib in parser comparison table.
- Fix HTML5 compliance scores in parser comparison table in README.md.
- Update parser comparison table in README.md with compliance scores and additional parsers.
- Remove empty test summary file.
- Add checks for html5lib-tests symlinks in test runner.
- Rearrange performance benchmark tests and add correctness tests.
- Improve Pyodide testing: refactor wheel installation and enhance test structure.
- Fix Python version in CI configuration for PyPy.
- Refactor Pyodide testing: update installation method and improve test structure.
- Remove conditional execution for pre-commit hook in CI configuration.
- Add Pyodide testing and add PyPy to testing matrix in CI configuration.
- Fix typos and improve clarity in README.md.
- Rename ruff hook to ruff-check for consistency in pre-commit configuration.
- Refactor serialization and testing: streamline test format conversion, update test coverage, and remove redundant test file.
- Update Python version requirements to 3.10 in CI, README, and pyproject.toml for compatibility.
- Add coverage to CI and pre-commit.
- Update CI Python version matrix to include 3.13, 3.14, and 3.15-dev for broader compatibility.
- Update Python version to >=3.9 requirements in CI and pyproject.toml for compatibility.
- Add "exe001" to ruff ignore list for improved linting flexibility.
- Specify ruff version in pyproject.toml for consistent dependency management.
- Remove unnecessary blank lines in `profile_real.py` and `run_tests.py` for improved readability.
- Refactor whitespace for consistency in benchmark and fuzz scripts; remove unnecessary blank lines in profile and test scripts.
- Fix ruff errors.
- Add CI workflow and pre-commit configuration for automated testing.
- Update installation instructions and add development dependencies.
- Add README.md for test setup and execution instructions.
- Update README.md for clarity and consistency in messaging.
