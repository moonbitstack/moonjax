"""Write docs/api.html from every package's pkg.generated.mbti interface and the
`///` doc comments in its sources, so the reference follows the code.

Usage: python3 scripts/gen_api.py (from anywhere; paths are resolved from this file).
"""

import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
MBTI = "pkg.generated.mbti"

PACKAGES = [
    (
        "moonjax",
        "src",
        "The root package: re-exports of tensors, array operations, pytree and state-tree helpers, transforms, Jaxpr types and JIT entry points.",
    ),
    (
        "spec",
        "src/spec",
        "Three-state Tensor and ten dtypes, slicing, gather/scatter, convolution, FFT, linear algebra, reductions, custom VJP/JVP rules, the open PrimitiveRule, Pytree and TraceHandler contracts, and the primitive registry.",
    ),
    (
        "ir",
        "src/ir",
        "The twelve-meta-primitive typed SSA Jaxpr, DCE, CSE, egraph equality saturation, linearization, tile planning, pretty printing and evaluation.",
    ),
    (
        "trace",
        "src/trace",
        "The layered runtime trace stack: grad, value_and_grad, jvp, vjp, hvp, jacfwd, jacrev, hessian, jet, vmap, cond, scan, associative_scan, while_loop, checkpointing, fixed_point, Tape, PrngKey and mixed-precision autocast.",
    ),
    (
        "tree",
        "src/tree",
        "Flat state trees: GraphDef/GraphState split and merge, VarRef handles, path flattening, mapping and filters used by state-aware transforms.",
    ),
    (
        "ast",
        "src/ast",
        "Compile-time moonast generators for #jax.pytree, #jax.fn and #jax.grad.",
    ),
    (
        "jit",
        "src/jit",
        "Jaxpr optimization and lowering to moonggml with compilation caching, argument donation, JitConfig, DeviceMesh, sharding, NamedSharding, pmap and shard_map.",
    ),
    (
        "opt",
        "src/opt",
        "Pure Pytree Optax-grade gradient transformation algebra: GradTransform, Chain, Scale, WeightDecay, ClipNorm, Sgd, Adam, adamw, Lion and dynamic mixed-precision GradScaler.",
    ),
    (
        "laws",
        "src/laws",
        "Pure invariants checked with moon prove: trace levels, vmap axes, broadcast ranks, donation bounds, convolution lengths, gather indices and sharding partitions.",
    ),
]

DECL_NAME = re.compile(
    r"^pub(?:\([a-z]+\))?\s+(fn|struct|enum|suberror|typealias|type|let|trait)\b"
)
TYPE_HEAD = re.compile(
    r"^pub(?:\([a-z]+\))?\s+(enum|struct|suberror|trait)\s+(\w+)"
)
FN_NAME = re.compile(
    r"^pub(?:\([a-z]+\))?\s+fn(?:\[[^\]]*\])?\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)"
)
USING_HEAD = re.compile(r"^pub\s+using\s+@(\w+)\s*\{$")
IMPL_HEAD = re.compile(r"^pub\s+impl\b")


def balanced(text):
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = []
    for ch in text:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in ")]}" and stack and stack[-1] == ch:
            stack.pop()
    return not stack


def source_docs(folder):
    """Doc comment blocks directly above public declarations, keyed by name."""
    out = {}
    base = ROOT / folder
    for path in sorted(base.glob("*.mbt")):
        if path.name.endswith("_test.mbt") or path.name.endswith("_wbtest.mbt"):
            continue
        pending = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            stripped = raw.strip()
            if stripped == "///|":
                pending = []
                continue
            if stripped.startswith("///"):
                pending.append(stripped[3:].strip())
                continue
            if stripped.startswith("#"):
                continue
            if stripped == "":
                continue
            m = DECL_NAME.match(stripped)
            if m:
                name_match = None
                if m.group(1) == "fn":
                    name_match = FN_NAME.match(stripped)
                else:
                    t = re.match(
                        r"^pub(?:\([a-z]+\))?\s+" + m.group(1) + r"\s+([A-Za-z_]\w*)",
                        stripped,
                    )
                    if t:
                        name_match = t
                if name_match and pending:
                    name = name_match.group(1)
                    out.setdefault(name, "\n".join(pending))
                pending = []
                continue
            pending = []
    return out


def parse_mbti(folder):
    lines = (ROOT / folder / MBTI).read_text(encoding="utf-8").splitlines()
    items = []
    derives = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            i += 1
            continue
        if stripped.startswith("#derive("):
            inner = stripped[len("#derive("):].rstrip(")")
            derives = [p.strip().split(".")[-1] for p in inner.split(",")]
            i += 1
            continue
        if stripped.startswith("pub using "):
            module = stripped.split("@")[1].split()[0].rstrip("{").strip()
            block = [stripped]
            depth = stripped.count("{") - stripped.count("}")
            i += 1
            while i < n and depth > 0:
                block.append(lines[i].rstrip())
                depth += lines[i].count("{") - lines[i].count("}")
                i += 1
            names = []
            for entry in " ".join(b.strip() for b in block[1:-1]).split(","):
                entry = entry.strip()
                if not entry:
                    continue
                entry = re.sub(r"^(type|trait)\s+", "", entry)
                names.append((re.sub(r"^(type|trait)\s+", "", entry), entry))
            items.append({"kind": "using", "module": module, "block": block, "names": names})
            continue
        if IMPL_HEAD.match(stripped):
            sig = stripped
            i += 1
            while i < n and not balanced(sig):
                sig += "\n" + lines[i].rstrip()
                i += 1
            items.append({"kind": "impl", "sig": sig, "name": sig})
            continue
        mt = TYPE_HEAD.match(stripped)
        if mt:
            kind, name = mt.group(1), mt.group(2)
            head = stripped.rstrip(" {").strip()
            depth = stripped.count("{") - stripped.count("}")
            body_lines = []
            i += 1
            while i < n and depth > 0:
                body_lines.append(lines[i].rstrip())
                depth += lines[i].count("{") - lines[i].count("}")
                i += 1
            body = []
            for bl in body_lines:
                b = bl.strip()
                if b and b != "}":
                    body.append(b)
            items.append({
                "kind": kind,
                "name": name,
                "sig": head,
                "body": body,
                "derives": derives,
            })
            derives = []
            continue
        mf = FN_NAME.match(stripped)
        if mf or stripped.startswith("pub fn"):
            sig = stripped
            i += 1
            while i < n and not balanced(sig):
                sig += "\n" + lines[i].rstrip()
                i += 1
            if mf:
                raw_name = mf.group(1)
                if "::" in raw_name:
                    owner, method = raw_name.split("::", 1)
                    items.append({"kind": "method", "name": raw_name, "owner": owner, "method": method, "sig": sig})
                else:
                    items.append({"kind": "fn", "name": raw_name, "sig": sig})
            continue
        if stripped.startswith("pub "):
            m = re.match(r"^pub(?:\([a-z]+\))?\s+(let|typealias|type)\s+([A-Za-z_]\w*)", stripped)
            if m:
                items.append({"kind": m.group(1), "name": m.group(2), "sig": stripped, "derives": derives})
                derives = []
            i += 1
            continue
        i += 1
    return items


def inline(text):
    escaped = html.escape(text, quote=False)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    return escaped


def prose(text):
    if not text:
        return ""
    out = []
    blocks = re.split(r"\n\s*\n", text.strip())
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if block.startswith("```"):
            lines = block.splitlines()
            code = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
            out.append(f'<pre class="code">{html.escape(code)}</pre>')
            continue
        paragraph = " ".join(line.strip() for line in block.splitlines())
        out.append(f"<p>{inline(paragraph)}</p>")
    return "\n".join(out)


def anchor(pkg, name):
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return f"{pkg}-{slug}"


def variant_note(name):
    return name


def render_type(pkg, item, methods, pkg_docs):
    kind = item["kind"]
    name = item["name"]
    aid = anchor(pkg, name)
    doc = pkg_docs.get(name, "")
    parts = []
    search_bits = [name, item["sig"]]
    parts.append(f'<div class="entry" id="{aid}" data-search="">')
    parts.append(f'<div class="entry-head"><span class="kind">{kind}</span><h3>{html.escape(name)}</h3></div>')
    if doc:
        parts.append(f'<div class="doc">{prose(doc)}</div>')
    parts.append(f'<pre class="sig">{html.escape(item["sig"])}</pre>')
    body = item.get("body") or []
    if kind in ("enum", "suberror"):
        if body:
            lis = []
            for v in body:
                note = pkg_docs.get(f"{name}.{v.split('(')[0].strip()}", "")
                esc = html.escape(v)
                search_bits.append(v)
                lis.append(f"<li>{esc}" + (f"<small>{inline(note)}</small>" if note else "") + "</li>")
            parts.append(f'<ul class="variants">{"".join(lis)}</ul>')
    elif kind == "struct":
        if body:
            lis = []
            for field in body:
                fname = field.split(":")[0].strip()
                note = pkg_docs.get(f"{name}.{fname}", "")
                search_bits.append(field)
                lis.append(f"<li>{html.escape(field)}" + (f"<small>{inline(note)}</small>" if note else "") + "</li>")
            parts.append(f'<ul class="variants">{"".join(lis)}</ul>')
    elif kind == "trait":
        for sig in body:
            m = re.match(r"fn\s+(\w+)", sig)
            mname = m.group(1) if m else sig
            tdoc = pkg_docs.get(f"{name}::{mname}", "")
            search_bits += [sig, mname]
            parts.append('<div class="member">')
            parts.append(f'<pre class="sig">{html.escape(sig)}</pre>')
            if tdoc:
                parts.append(f'<div class="doc">{prose(tdoc)}</div>')
            parts.append("</div>")
    traits_note = []
    if item.get("derives"):
        traits_note.append("derives " + ", ".join(item["derives"]))
    if traits_note:
        parts.append(f'<p class="impl-note">#derive {" ".join(item["derives"])}</p>')
        search_bits += item["derives"]
    for m in methods:
        mdoc = pkg_docs.get(m["name"], "")
        mid = anchor(pkg, m["name"])
        search_bits += [m["name"], m["sig"]]
        if mdoc:
            search_bits.append(mdoc)
        parts.append(f'<div class="member" id="{mid}">')
        parts.append(f'<pre class="sig">{html.escape(m["sig"])}</pre>')
        if mdoc:
            parts.append(f'<div class="doc">{prose(mdoc)}</div>')
        parts.append("</div>")
    parts.append("</div>")
    rendered = "\n".join(parts)
    needle = 'data-search=""'
    terms = " ".join(search_bits).lower().replace('"', "&quot;")
    rendered = rendered.replace(needle, f'data-search="{html.escape(terms, quote=True)}"', 1)
    return rendered


def render_using(pkg, item):
    module = item["module"]
    names = item["names"]
    full = " ".join(raw for _, raw in names)
    search = html.escape(f"pub using @{module} {full}".lower(), quote=True)
    lis = "".join(f"<li>{html.escape(raw)}</li>" for _, raw in names)
    block = "\n".join(item["block"])
    return (
        f'<div class="entry reexport-block" id="{anchor(pkg, "using-" + module)}" data-search="{search}">'
        f'<div class="entry-head"><span class="kind">using</span><h3>@{html.escape(module)}</h3></div>'
        f'<pre class="sig">{html.escape(block)}</pre>'
        f'<ul class="reexports">{lis}</ul></div>'
    )


def declared_names(folder):
    """Every public identifier the interface declares, so none can be left off."""
    text = (ROOT / folder / MBTI).read_text(encoding="utf-8")
    names = []
    for line in text.splitlines():
        s = line.strip()
        m = TYPE_HEAD.match(s)
        if m:
            names.append(m.group(2))
            continue
        m = FN_NAME.match(s)
        if m:
            names.append(m.group(1))
            continue
        m = re.match(r"^pub(?:\([a-z]+\))?\s+(?:let|typealias|type)\s+([A-Za-z_]\w*)", s)
        if m:
            names.append(m.group(1))
    # names inside pub using blocks
    for block in re.findall(r"pub\s+using\s+@\w+\s*\{(.*?)\}", text, re.S):
        for entry in block.replace("\n", " ").split(","):
            entry = entry.strip()
            if not entry:
                continue
            entry = re.sub(r"^(type|trait)\s+", "", entry)
            names.append(entry)
    return names


def render():
    nav, body = [], []
    total_entries = 0
    all_docs = {}
    for _pkg, _folder, _intro in PACKAGES:
        for _k, _v in source_docs(_folder).items():
            all_docs.setdefault(_k, _v)
    for pkg, folder, intro in PACKAGES:
        items = parse_mbti(folder)
        pkg_docs = all_docs if pkg == "moonjax" else source_docs(folder)
        types = [i for i in items if i["kind"] in ("enum", "struct", "suberror", "trait")]
        lets = [i for i in items if i["kind"] == "let"]
        fns = [i for i in items if i["kind"] == "fn"]
        impls = [i for i in items if i["kind"] == "impl"]
        usings = [i for i in items if i["kind"] == "using"]
        methods_by_owner = {}
        for it in items:
            if it["kind"] == "method":
                methods_by_owner.setdefault(it["owner"], []).append(it)
        for v in methods_by_owner.values():
            v.sort(key=lambda x: x["name"].lower())
        lets.sort(key=lambda x: x["name"].lower())
        fns.sort(key=lambda x: x["name"].lower())
        types.sort(key=lambda x: x["name"].lower())

        count = len(types) + len(lets) + len(fns) + len(impls) + len(usings) + sum(len(v) for v in methods_by_owner.values())
        total_entries += count
        route = "moonbitstack/moonjax" if pkg == "moonjax" else f"moonbitstack/moonjax/{pkg}"
        nav.append(f'<a href="#pkg-{pkg}">{pkg} <span class="muted">· {count}</span></a>')
        if types:
            nav.append('<div class="nav-sub">')
            for t in types:
                nav.append(f'<a href="#{anchor(pkg, t["name"])}">{html.escape(t["name"])}</a>')
            nav.append("</div>")

        body.append(f'<details class="pkg" id="pkg-{pkg}" open>')
        body.append(
            f'<summary><h2>{pkg}</h2><span class="count">{count} items</span>'
            f'<span class="route">{route}</span></summary>'
        )
        body.append(f'<p class="pkg-intro">{html.escape(intro)}</p>')

        if types:
            body.append('<p class="readout-title" style="margin-top:24px">Types</p>')
            for t in types:
                body.append(render_type(pkg, t, methods_by_owner.get(t["name"], []), pkg_docs))
        if lets:
            body.append('<p class="readout-title" style="margin-top:24px">Values</p>')
            for lv in lets:
                doc = pkg_docs.get(lv["name"], "")
                search = f"{lv['name']} {lv['sig']} {doc}".lower()
                body.append(
                    f'<div class="entry" id="{anchor(pkg, lv["name"])}" data-search="{html.escape(search, quote=True)}">'
                    f'<div class="entry-head"><span class="kind">let</span><h3>{html.escape(lv["name"])}</h3></div>'
                    + (f'<div class="doc">{prose(doc)}</div>' if doc else "")
                    + f'<pre class="sig">{html.escape(lv["sig"])}</pre></div>'
                )
        if fns:
            body.append('<p class="readout-title" style="margin-top:24px">Functions</p>')
            for f in fns:
                doc = pkg_docs.get(f["name"], "")
                search = f"{f['name']} {f['sig']} {doc}".lower()
                body.append(
                    f'<div class="entry" id="{anchor(pkg, f["name"])}" data-search="{html.escape(search, quote=True)}">'
                    f'<div class="entry-head"><span class="kind">fn</span><h3>{html.escape(f["name"])}</h3></div>'
                    + (f'<div class="doc">{prose(doc)}</div>' if doc else "")
                    + f'<pre class="sig">{html.escape(f["sig"])}</pre></div>'
                )
        if impls:
            body.append('<p class="readout-title" style="margin-top:24px">Implementations</p>')
            for impl in impls:
                search = impl["sig"].lower()
                body.append(
                    f'<div class="entry" id="{anchor(pkg, impl["sig"])}" data-search="{html.escape(search, quote=True)}">'
                    f'<div class="entry-head"><span class="kind">impl</span><h3>{html.escape(impl["sig"].splitlines()[0])}</h3></div>'
                    f'<pre class="sig">{html.escape(impl["sig"])}</pre></div>'
                )
        if usings:
            body.append('<p class="readout-title" style="margin-top:24px">Re-exports</p>')
            for u in usings:
                body.append(render_using(pkg, u))
        if not types and not fns and not impls and not usings:
            body.append('<p class="muted">No public declarations in this package.</p>')
        body.append("</details>")

        rendered_pkg = "\n".join(body[body.index(f'<details class="pkg" id="pkg-{pkg}" open>'):])
        for name in declared_names(folder):
            leaf = name.split("::")[-1]
            if html.escape(name) not in rendered_pkg and html.escape(leaf) not in rendered_pkg:
                raise SystemExit(f"{pkg}: interface item {name} is missing from the reference")

    summary_en = f"{len(PACKAGES)} packages · {total_entries} public entries — types, traits, transforms and re-exports."
    page = (DOCS / "api.template.html").read_text(encoding="utf-8")
    page = page.replace("<!-- summary -->", html.escape(summary_en))
    page = page.replace("<!-- nav -->", "\n".join(nav))
    page = page.replace("<!-- body -->", "\n".join(body))
    (DOCS / "api.html").write_text(page, encoding="utf-8", newline="\n")
    print(f"docs/api.html: {len(PACKAGES)} packages, {total_entries} public entries")


if __name__ == "__main__":
    render()
