//! Kernel launch table: every `gpu!` launch site and every `KernelLauncher`
//! impl of the reference, extracted from the source text.
//!
//! The launchers are private (`infire::cuda` is not exported), so this is the
//! documentation-backed part of the fixtures: the inventory is exact and
//! mechanical, and the curated Llama 3 dense entries carry the source lines
//! each value was read from. The harness verifies those anchors on every run.

use std::collections::BTreeMap;
use std::path::Path;

use proc_macro2::{Delimiter, Spacing, TokenStream, TokenTree};

use crate::json::J;
use crate::util::Result;
use crate::{Context, ensure, obj};

const KERNELS_DIR: &str = "infire/src/cuda/kernels";

/// One `gpu!` invocation with the builder chain that follows it.
pub(super) struct Site {
    pub(super) file: String,
    pub(super) line: usize,
    pub(super) impl_type: Option<String>,
    pub(super) trait_: Option<String>,
    pub(super) fn_name: Option<String>,
    pub(super) macro_name: Option<String>,
    /// `method` for `gpu!(module.func(args))`, `named` for
    /// `gpu!(module, name, args: (..))`.
    form: &'static str,
    module: String,
    kernel_name: String,
    args: Vec<String>,
    /// `(builder method, argument)` in source order.
    pub(super) chain: Vec<(String, String)>,
    /// `self.name(..)` calls in the chain arguments, for helper resolution.
    chain_idents: Vec<String>,
    /// Local the `gpu!` result is bound to when the chain is written on a
    /// later statement.
    chain_via: Option<String>,
    /// The launch exists only in a unit test.
    test_only: bool,
}

#[derive(Default, Clone)]
struct Ctx {
    impl_type: Option<String>,
    trait_: Option<String>,
    fn_name: Option<String>,
    macro_name: Option<String>,
}

/// A function defined directly in an impl block.
pub(super) struct FnDef {
    pub(super) impl_type: String,
    pub(super) trait_: Option<String>,
    pub(super) name: String,
    pub(super) body: String,
}

#[derive(Default)]
struct Scan {
    sites: Vec<Site>,
    fns: Vec<FnDef>,
    /// File-level `const NAME: T = value;`
    consts: BTreeMap<String, String>,
}

pub fn generate(ctx: &mut Context) -> Result<()> {
    let dir = ctx.reference_dir.join(KERNELS_DIR);
    let mut files = Vec::new();
    for entry in std::fs::read_dir(&dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "rs") {
            files.push(path);
        }
    }
    files.sort();
    ensure!(!files.is_empty(), "no kernel sources under {}", dir.display());
    let mut sources = BTreeMap::new();
    for path in &files {
        let name = path.file_name().unwrap().to_str().unwrap().to_string();
        sources.insert(name, std::fs::read_to_string(path)?);
    }

    let mut scan = Scan::default();
    let mut test_files = Vec::new();
    let mut textual_sites = 0;
    for (name, src) in &sources {
        let rel = format!("{KERNELS_DIR}/{name}");
        let tokens: TokenStream = src
            .parse()
            .map_err(|err| crate::util::HarnessError(format!("{rel}: {err}")))?;
        let tokens: Vec<TokenTree> = tokens.into_iter().collect();
        let (test_ranges, test_modules) = test_items(&tokens);
        if name == "mod.rs" {
            // `#[cfg(test)] mod x;` compiles `x.rs` for tests only.
            test_files.extend(test_modules);
        }
        let before = scan.sites.len();
        scan_level(&tokens, &Ctx::default(), &rel, &test_ranges, &mut scan);
        collect_consts(&tokens, &mut scan.consts);
        // Every `gpu!(` on a non-comment line must have been parsed.
        let textual = src
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .map(|line| line.matches("gpu!(").count())
            .sum::<usize>();
        ensure!(
            scan.sites.len() - before == textual,
            "{rel}: {textual} launch sites in the text, {} parsed",
            scan.sites.len() - before
        );
        textual_sites += textual;
    }
    for site in &mut scan.sites {
        if test_files.contains(&site.file.rsplit('/').next().unwrap_or("").to_string()) {
            site.test_only = true;
        }
    }
    ensure!(
        textual_sites == scan.sites.len(),
        "{textual_sites} `gpu!(` occurrences in the source but {} launch sites parsed",
        scan.sites.len()
    );

    let sites: Vec<J> = scan
        .sites
        .iter()
        .map(|site| site_json(site, &helpers_of(site, &scan.fns), &scan.consts))
        .collect();

    let mut launchers = Vec::new();
    for f in &scan.fns {
        if f.name == "name" && is_kernel_launcher(f.trait_.as_deref()) {
            launchers.push(launcher_json(f, &scan));
        }
    }
    ensure!(
        launchers.len() >= 40,
        "only {} KernelLauncher impls found",
        launchers.len()
    );

    let curated = curated::table(&ctx.reference_dir, &scan.sites, &scan.fns)?;
    let sites_len = sites.len();
    let test_sites = scan.sites.iter().filter(|site| site.test_only).count();
    let launchers_len = launchers.len();
    let fixture = obj! {
        "schema" => "infire.golden.kernel_launch/1",
        "source" => "infire/src/cuda/kernels/*.rs (gpu! launch sites and KernelLauncher impls); the gpu! builder is cuda-jit/src/kernel_module.rs",
        "provenance" => "static_extraction",
        "semantics" => obj! {
            "sites" => "One record per gpu!(...) invocation, in source order. line is the line of the gpu token; test_only marks a launch that exists only in a unit test. form method is the shorthand gpu!(module.func(args)), whose kernel name is the function identifier; form named passes the kernel name expression. args are the kernel argument expressions in order. chain lists the KernelCall builder calls with their argument expression: those written directly on the invocation, or, when chain_via is set, those applied later to the local it was bound to. The builder defaults are grid (1, 1, 1), block (1, 1, 1), smem 0 and no cluster; grid_x, grid_y, grid_z, block_x, smem and cluster_x give the last expression assigned to that field (block_x is 1024 when the chain uses block_x_max_1024). helpers holds the bodies of the impl functions the chain calls through self, consts the file-level constants the chain names. Expressions are printed from the tokens: whitespace is normalised and comments dropped.",
            "enclosing" => "impl_type and trait are the impl block around the site (trait is absent for an inherent impl), fn the function that contains it and macro the macro_rules body it is written in, if any. kernel_launcher_impl is true for a site inside the KernelLauncher impl of its type.",
            "launchers" => "One record per `impl KernelLauncher for ..`: name, smem, cluster_size and prefill_batch are the trait method bodies (null when the default applies: no shared-memory attribute, no cluster, prefill_batch 1). new_string_literals are the string literals of the type's constructor, which hold the kernel-name templates. KernelCompiler::new compiles the kernels of a launcher set sorted by name and takes the first prefill_batch for CudaKernels::prefill_batch.",
            "curated" => "kernel_launch/llama3_dense.json lists the launch tuples of the Llama 3 dense path for representative shapes. Every value there cites the source lines it was read from; the harness verifies each anchor against the reference text and each entry against this inventory on every run.",
        },
        "counts" => obj! {
            "files" => sources.len(),
            "sites" => sites_len,
            "test_sites" => test_sites,
            "launchers" => launchers_len,
        },
        "sites" => sites,
        "launchers" => launchers,
    };
    ctx.fixtures.add("kernel_launch/sites.json", &fixture)?;
    ctx.fixtures.note("kernel_launch/sites.json", "sites", sites_len);
    ctx.fixtures.note("kernel_launch/sites.json", "launchers", launchers_len);
    ctx.fixtures.add("kernel_launch/llama3_dense.json", &curated)?;
    Ok(())
}

impl Site {
    /// `file name:line` of the launch.
    pub(super) fn id(&self) -> String {
        format!(
            "{}:{}",
            self.file.rsplit('/').next().unwrap_or(&self.file),
            self.line
        )
    }
}

/// Bodies of the impl functions a site's chain calls through `self`,
/// resolved transitively within the site's impl.
pub(super) fn helpers_of(site: &Site, fns: &[FnDef]) -> BTreeMap<String, String> {
    let mut helpers = BTreeMap::new();
    let Some(impl_type) = &site.impl_type else {
        return helpers;
    };
    let mut queue = site.chain_idents.clone();
    while let Some(ident) = queue.pop() {
        if helpers.contains_key(&ident) {
            continue;
        }
        if let Some(body) = fns
            .iter()
            .find(|f| &f.impl_type == impl_type && f.name == ident)
            .map(|f| f.body.clone())
        {
            queue.extend(self_calls(&body));
            helpers.insert(ident, body);
        }
    }
    helpers
}

fn is_kernel_launcher(trait_: Option<&str>) -> bool {
    trait_.is_some_and(|t| t.replace(' ', "").ends_with("KernelLauncher"))
}

fn text(tokens: &[TokenTree]) -> String {
    compact(&TokenStream::from_iter(tokens.iter().cloned()))
}

/// Renders tokens with minimal whitespace: none around `.`, `::`, call
/// parentheses and separators, none after `&`, none between joint punctuation.
fn compact(stream: &TokenStream) -> String {
    let tokens: Vec<TokenTree> = stream.clone().into_iter().collect();
    let mut out = String::new();
    for (index, token) in tokens.iter().enumerate() {
        let prev = index.checked_sub(1).map(|i| &tokens[i]);
        let piece = match token {
            TokenTree::Group(group) => {
                let (open, close) = match group.delimiter() {
                    Delimiter::Parenthesis => ("(", ")"),
                    Delimiter::Brace => ("{ ", " }"),
                    Delimiter::Bracket => ("[", "]"),
                    Delimiter::None => ("", ""),
                };
                format!("{open}{}{close}", compact(&group.stream()))
            }
            other => other.to_string(),
        };
        if prev.is_some_and(|prev| space_between(prev, token)) {
            out.push(' ');
        }
        out.push_str(&piece);
    }
    out
}

fn space_between(left: &TokenTree, right: &TokenTree) -> bool {
    match (left, right) {
        (TokenTree::Punct(p), _) if p.spacing() == Spacing::Joint => false,
        // Path separators, field access and references bind tight.
        (TokenTree::Punct(p), _) => !matches!(p.as_char(), '.' | '&' | ':' | '!' | '$'),
        (_, TokenTree::Punct(p)) => !matches!(p.as_char(), ',' | ';' | ')' | ']' | '.' | ':' | '!'),
        (TokenTree::Ident(_), TokenTree::Group(g)) => match g.delimiter() {
            Delimiter::Bracket => false,
            Delimiter::Parenthesis => matches!(
                ident_of(Some(left)).as_deref(),
                Some("if" | "while" | "for" | "match" | "return" | "in" | "let")
            ),
            Delimiter::Brace | Delimiter::None => true,
        },
        (TokenTree::Group(g), TokenTree::Group(h)) => {
            h.delimiter() != Delimiter::Bracket
                || !matches!(g.delimiter(), Delimiter::Parenthesis | Delimiter::Bracket)
        }
        _ => true,
    }
}

/// A type or path: compact text without the spaces around `<`, `>` and `::`.
fn type_text(tokens: &[TokenTree]) -> String {
    text(tokens)
        .replace(" <", "<")
        .replace("< ", "<")
        .replace(" >", ">")
        .replace("> ", ">")
        .replace(":: ", "::")
        .replace(" ::", "::")
}

fn collect(token: Option<&TokenTree>) -> Vec<TokenTree> {
    match token {
        Some(TokenTree::Group(group)) => group.stream().into_iter().collect(),
        _ => Vec::new(),
    }
}

fn is_group(token: Option<&TokenTree>, delimiter: Delimiter) -> bool {
    matches!(token, Some(TokenTree::Group(g)) if g.delimiter() == delimiter)
}

fn ident_of(token: Option<&TokenTree>) -> Option<String> {
    match token {
        Some(TokenTree::Ident(ident)) => Some(ident.to_string()),
        _ => None,
    }
}

fn is_punct(token: Option<&TokenTree>, ch: char) -> bool {
    matches!(token, Some(TokenTree::Punct(p)) if p.as_char() == ch)
}

fn is_ident(token: Option<&TokenTree>, word: &str) -> bool {
    ident_of(token).as_deref() == Some(word)
}

/// Items carrying `#[cfg(test)]`: their line ranges, and the modules they
/// declare as separate files (`mod x;`).
#[allow(clippy::type_complexity)]
fn test_items(tokens: &[TokenTree]) -> (Vec<(usize, usize)>, Vec<String>) {
    let mut ranges = Vec::new();
    let mut modules = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if let TokenTree::Group(_) = &tokens[i] {
            let (inner_ranges, inner_modules) = test_items(&collect(Some(&tokens[i])));
            ranges.extend(inner_ranges);
            modules.extend(inner_modules);
        } else if is_punct(tokens.get(i), '#') {
            if let Some(TokenTree::Group(attr)) = tokens.get(i + 1) {
                let attr = compact(&attr.stream());
                if attr.starts_with("cfg(test)") || attr.starts_with("cfg(all(test") {
                    let mut j = i + 2;
                    while is_ident(tokens.get(j), "pub") || is_punct(tokens.get(j), '(') {
                        j += 1;
                    }
                    if is_ident(tokens.get(j), "mod") {
                        if let Some(TokenTree::Group(body)) = tokens.get(j + 2) {
                            ranges.push((body.span().start().line, body.span().end().line));
                        } else if let Some(name) = ident_of(tokens.get(j + 1)) {
                            modules.push(format!("{name}.rs"));
                        }
                    } else {
                        // The next brace group at this level is the item body.
                        let mut k = j;
                        while k < tokens.len() && !is_group(tokens.get(k), Delimiter::Brace) {
                            k += 1;
                        }
                        if let Some(TokenTree::Group(body)) = tokens.get(k) {
                            ranges.push((body.span().start().line, body.span().end().line));
                        }
                    }
                }
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    (ranges, modules)
}

/// Scans one token level. Brace groups are descended with the context of
/// their header: `impl .. {`, `fn .. {` and `macro_rules! .. {`.
fn scan_level(
    tokens: &[TokenTree],
    ctx: &Ctx,
    rel: &str,
    test_ranges: &[(usize, usize)],
    scan: &mut Scan,
) {
    let mut ctx = ctx.clone();
    let mut i = 0;
    while i < tokens.len() {
        let token = &tokens[i];
        if let TokenTree::Ident(ident) = token {
            match ident.to_string().as_str() {
                "gpu" if is_punct(tokens.get(i + 1), '!')
                    && is_group(tokens.get(i + 2), Delimiter::Parenthesis) =>
                {
                    let Some(TokenTree::Group(group)) = tokens.get(i + 2) else {
                        unreachable!()
                    };
                    let line = line_of(token);
                    let mut site = parse_gpu(&group.stream(), rel, line, &ctx);
                    let mut j = i + 3;
                    while is_punct(tokens.get(j), '.')
                        && matches!(tokens.get(j + 1), Some(TokenTree::Ident(_)))
                        && is_group(tokens.get(j + 2), Delimiter::Parenthesis)
                    {
                        let arg = text(&collect(tokens.get(j + 2)));
                        site.chain_idents.extend(self_calls(&arg));
                        site.chain
                            .push((ident_of(tokens.get(j + 1)).unwrap_or_default(), arg));
                        j += 3;
                    }
                    if site.chain.is_empty() {
                        attach_bound_chain(tokens, i, j, &mut site);
                    }
                    site.test_only = test_ranges.iter().any(|(a, b)| *a <= line && line <= *b);
                    scan.sites.push(site);
                    i = j;
                    continue;
                }
                "impl" => {
                    let mut j = i + 1;
                    while j < tokens.len() && !is_group(tokens.get(j), Delimiter::Brace) {
                        j += 1;
                    }
                    if is_group(tokens.get(j), Delimiter::Brace) {
                        let mut inner = ctx.clone();
                        let header = &tokens[i + 1..j];
                        // `impl<..> Trait for Type where ..`: skip the generic
                        // parameters and the where clause.
                        let end = header
                            .iter()
                            .position(|t| is_ident(Some(t), "where"))
                            .unwrap_or(header.len());
                        let start = if is_punct(header.first(), '<') {
                            let mut depth = 0usize;
                            let mut close = 0;
                            for (at, token) in header.iter().enumerate() {
                                if is_punct(Some(token), '<') {
                                    depth += 1;
                                } else if is_punct(Some(token), '>')
                                    && !is_punct(at.checked_sub(1).and_then(|i| header.get(i)), '-')
                                {
                                    depth -= 1;
                                    if depth == 0 {
                                        close = at + 1;
                                        break;
                                    }
                                }
                            }
                            close
                        } else {
                            0
                        };
                        match header.iter().position(|t| is_ident(Some(t), "for")) {
                            Some(split) if split >= start => {
                                inner.trait_ = Some(type_text(&header[start..split]));
                                inner.impl_type = Some(type_text(&header[split + 1..end]));
                            }
                            _ => {
                                inner.trait_ = None;
                                inner.impl_type = Some(type_text(&header[start..end]));
                            }
                        }
                        scan_level(&collect(tokens.get(j)), &inner, rel, test_ranges, scan);
                        i = j + 1;
                        continue;
                    }
                }
                "fn" => {
                    if let Some(name) = ident_of(tokens.get(i + 1)) {
                        ctx.fn_name = Some(name.clone());
                        // The body is the next brace group of this level, if
                        // no `;` (trait declaration) comes first.
                        let mut j = i + 2;
                        while j < tokens.len()
                            && !is_group(tokens.get(j), Delimiter::Brace)
                            && !is_punct(tokens.get(j), ';')
                        {
                            j += 1;
                        }
                        if is_group(tokens.get(j), Delimiter::Brace) {
                            scan.fns.push(FnDef {
                                impl_type: ctx.impl_type.clone().unwrap_or_default(),
                                trait_: ctx.trait_.clone(),
                                name,
                                body: text(&collect(tokens.get(j))),
                            });
                        }
                    }
                }
                "macro_rules"
                    if is_punct(tokens.get(i + 1), '!')
                        && is_group(tokens.get(i + 3), Delimiter::Brace) =>
                {
                    if let Some(name) = ident_of(tokens.get(i + 2)) {
                        let mut inner = ctx.clone();
                        inner.macro_name = Some(name);
                        scan_level(&collect(tokens.get(i + 3)), &inner, rel, test_ranges, scan);
                        i += 4;
                        continue;
                    }
                }
                "struct" | "enum" | "union" | "trait" | "mod" | "use" | "const" | "static"
                | "type" => {
                    ctx.fn_name = None;
                }
                _ => {}
            }
        }
        if let TokenTree::Group(_) = token {
            scan_level(&collect(Some(token)), &ctx, rel, test_ranges, scan);
        }
        i += 1;
    }
}

/// `let call = gpu!(..); .. call.grid_x(..)`: collects the builder calls
/// applied to the local later on the same level.
fn attach_bound_chain(tokens: &[TokenTree], at: usize, after: usize, site: &mut Site) {
    let bound = at >= 3
        && is_punct(tokens.get(at - 1), '=')
        && is_ident(tokens.get(at - 3), "let");
    if !bound {
        return;
    }
    let Some(name) = ident_of(tokens.get(at - 2)) else {
        return;
    };
    let mut k = after;
    while k < tokens.len() {
        if is_ident(tokens.get(k), &name) && is_punct(tokens.get(k + 1), '.') {
            let mut m = k + 1;
            while is_punct(tokens.get(m), '.')
                && matches!(tokens.get(m + 1), Some(TokenTree::Ident(_)))
                && is_group(tokens.get(m + 2), Delimiter::Parenthesis)
            {
                let arg = text(&collect(tokens.get(m + 2)));
                site.chain_idents.extend(self_calls(&arg));
                site.chain
                    .push((ident_of(tokens.get(m + 1)).unwrap_or_default(), arg));
                m += 3;
            }
            if m > k + 1 {
                site.chain_via = Some(name);
            }
            return;
        }
        k += 1;
    }
}

fn line_of(token: &TokenTree) -> usize {
    token.span().start().line
}

/// `self.name(..)` calls inside an expression; fields are not calls.
fn self_calls(expr: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = expr;
    while let Some(start) = rest.find("self.") {
        let after = &rest[start + 5..];
        let name: String = after
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        let call = after[name.len()..].trim_start().starts_with('(');
        if !name.is_empty() && call {
            out.push(name);
        }
        rest = after;
    }
    out
}

fn parse_gpu(stream: &TokenStream, rel: &str, line: usize, ctx: &Ctx) -> Site {
    let tokens: Vec<TokenTree> = stream.clone().into_iter().collect();
    let module = tokens.first().and_then(|t| ident_of(Some(t))).unwrap_or_default();
    let (form, kernel_name, args): (&'static str, String, Vec<String>) =
        if is_punct(tokens.get(1), '.') {
            ("method", ident_of(tokens.get(2)).unwrap_or_default(), split_args(tokens.get(3)))
        } else {
            // module , <name tokens> , args : ( .. )
            let end = tokens
                .windows(4)
                .position(|w| {
                    is_punct(Some(&w[0]), ',')
                        && is_ident(Some(&w[1]), "args")
                        && is_punct(Some(&w[2]), ':')
                })
                .unwrap_or(1);
            ("named", text(&tokens[2..end]), split_args(tokens.get(end + 3)))
        };
    Site {
        file: rel.to_string(),
        line,
        impl_type: ctx.impl_type.clone(),
        trait_: ctx.trait_.clone(),
        fn_name: ctx.fn_name.clone(),
        macro_name: ctx.macro_name.clone(),
        form,
        module,
        kernel_name,
        args,
        chain: Vec::new(),
        chain_idents: Vec::new(),
        chain_via: None,
        test_only: false,
    }
}

fn split_args(group: Option<&TokenTree>) -> Vec<String> {
    let mut out = Vec::new();
    let mut current: Vec<TokenTree> = Vec::new();
    for token in collect(group) {
        if matches!(&token, TokenTree::Punct(p) if p.as_char() == ',') {
            if !current.is_empty() {
                out.push(text(&current));
            }
            current.clear();
        } else {
            current.push(token);
        }
    }
    if !current.is_empty() {
        out.push(text(&current));
    }
    out
}

/// The last value set for a builder field, if the chain sets it.
fn chain_value(site: &Site, method: &str) -> Option<String> {
    site.chain
        .iter()
        .rev()
        .find(|(name, _)| name == method)
        .map(|(_, arg)| arg.clone())
}

fn site_json(site: &Site, helpers: &BTreeMap<String, String>, consts: &BTreeMap<String, String>) -> J {
    let set = |method: &str| chain_value(site, method).map(J::Str);
    let max_block = site.chain.iter().any(|(m, _)| m == "block_x_max_1024");
    let words: Vec<String> = site
        .chain
        .iter()
        .flat_map(|(_, arg)| {
            arg.split(|c: char| !c.is_alphanumeric() && c != '_')
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .collect();
    obj! {
        "id" => site.id(),
        "file" => site.file.as_str(),
        "line" => site.line,
        "enclosing" => obj! {
            "impl_type" => site.impl_type.as_deref(),
            "trait" => site.trait_.as_deref(),
            "fn" => site.fn_name.as_deref(),
            "macro" => site.macro_name.as_deref(),
        },
        "kernel_launcher_impl" => is_kernel_launcher(site.trait_.as_deref()),
        "test_only" => site.test_only,
        "chain_via" => site.chain_via.as_deref(),
        "form" => site.form,
        "module" => site.module.as_str(),
        "kernel_name" => site.kernel_name.as_str(),
        "args" => site.args.clone(),
        "chain" => site
            .chain
            .iter()
            .map(|(method, arg)| obj! {"method" => method.as_str(), "arg" => arg.as_str()})
            .collect::<Vec<J>>(),
        "grid_x" => set("grid_x"),
        "grid_y" => set("grid_y"),
        "grid_z" => set("grid_z"),
        "block_x" => if max_block { Some(J::str("1024")) } else { set("block_x") },
        "smem" => set("smem"),
        "cluster_x" => set("cluster_x"),
        "helpers" => J::Obj(
            helpers
                .iter()
                .map(|(k, v)| (k.clone(), J::str(v.clone())))
                .collect(),
        ),
        "consts" => J::Obj(
            consts
                .iter()
                .filter(|(k, _)| words.iter().any(|w| w == *k))
                .map(|(k, v)| (k.clone(), J::str(v.clone())))
                .collect(),
        ),
    }
}

fn launcher_json(name_fn: &FnDef, scan: &Scan) -> J {
    let method = |wanted: &str| {
        scan.fns
            .iter()
            .find(|f| f.impl_type == name_fn.impl_type && f.name == wanted && f.trait_.is_some())
            .map(|f| f.body.trim().trim_end_matches(';').to_string())
    };
    let new_strings: Vec<J> = scan
        .fns
        .iter()
        .filter(|f| f.impl_type == name_fn.impl_type && f.name == "new" && f.trait_.is_none())
        .flat_map(|f| string_literals(&f.body))
        .collect();
    obj! {
        "type" => name_fn.impl_type.as_str(),
        "name" => name_fn.body.trim().trim_end_matches(';'),
        "smem" => method("smem"),
        "cluster_size" => method("cluster_size"),
        "prefill_batch" => method("prefill_batch"),
        "new_string_literals" => new_strings,
    }
}

/// String literals anywhere in the code, unquoted.
fn string_literals(body: &str) -> Vec<J> {
    fn visit(stream: TokenStream, out: &mut Vec<J>) {
        for token in stream {
            match token {
                TokenTree::Group(group) => visit(group.stream(), out),
                TokenTree::Literal(lit) => {
                    let lit = lit.to_string();
                    if lit.starts_with('"') && lit.ends_with('"') && lit.len() >= 2 {
                        out.push(J::str(lit[1..lit.len() - 1].to_string()));
                    }
                }
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    if let Ok(stream) = body.parse::<TokenStream>() {
        visit(stream, &mut out);
    }
    out
}

fn collect_consts(tokens: &[TokenTree], consts: &mut BTreeMap<String, String>) {
    let mut i = 0;
    while i + 1 < tokens.len() {
        if is_ident(Some(&tokens[i]), "const") {
            if let Some(name) = ident_of(tokens.get(i + 1)) {
                if let Some(eq) = tokens[i..]
                    .iter()
                    .position(|t| matches!(t, TokenTree::Punct(p) if p.as_char() == '='))
                {
                    let end = tokens[i + eq..]
                        .iter()
                        .position(|t| matches!(t, TokenTree::Punct(p) if p.as_char() == ';'))
                        .map(|e| i + eq + e)
                        .unwrap_or(tokens.len());
                    consts.insert(name, text(&tokens[i + eq + 1..end]));
                }
            }
        }
        i += 1;
    }
}

/// Loads reference sources for the evidence anchors.
pub(super) struct Sources(BTreeMap<String, String>);

impl Sources {
    pub(super) fn load(reference: &Path, files: &[&str]) -> Result<Self> {
        let mut map = BTreeMap::new();
        for rel in files {
            map.insert(rel.to_string(), std::fs::read_to_string(reference.join(rel))?);
        }
        Ok(Self(map))
    }

    fn lines(&self, rel: &str) -> Result<Vec<&str>> {
        self.0
            .get(rel)
            .map(|src| src.lines().collect())
            .ok_or_else(|| crate::util::HarnessError(format!("{rel} was not loaded")))
    }
}

/// A source citation: `needle` must occur in the lines `start..=end` of
/// `file`, ignoring whitespace. Line numbers are 1-based.
pub(super) struct Anchor {
    pub(super) file: &'static str,
    pub(super) lines: (usize, usize),
    pub(super) needle: &'static str,
}

/// `text` without whitespace: anchors match across line breaks.
fn normalise(text: &str) -> String {
    text.chars().filter(|c| !c.is_whitespace()).collect()
}

pub(super) fn check_anchor(sources: &Sources, anchor: &Anchor) -> Result<J> {
    let lines = sources.lines(anchor.file)?;
    ensure!(
        anchor.lines.0 >= 1 && anchor.lines.1 >= anchor.lines.0 && anchor.lines.1 <= lines.len(),
        "{}: lines {:?} are outside the file ({} lines)",
        anchor.file,
        anchor.lines,
        lines.len()
    );
    let excerpt = normalise(&lines[anchor.lines.0 - 1..anchor.lines.1].join("\n"));
    ensure!(
        excerpt.contains(&normalise(anchor.needle)),
        "{}:{}-{} no longer contains {:?}",
        anchor.file,
        anchor.lines.0,
        anchor.lines.1,
        anchor.needle
    );
    Ok(obj! {
        "file" => anchor.file,
        "lines" => format!("{}-{}", anchor.lines.0, anchor.lines.1),
        "shows" => anchor.needle,
    })
}

mod curated;
