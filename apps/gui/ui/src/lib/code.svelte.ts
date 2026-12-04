// The code editor's open files. Kept here, outside the page, so they stay open (with their undo
// history and unsaved edits) while you look at other pages.
import { EditorState, type Extension } from "@codemirror/state";
import { EditorView, keymap, lineNumbers, highlightActiveLine, highlightActiveLineGutter, drawSelection, rectangularSelection, crosshairCursor, highlightSpecialChars, dropCursor } from "@codemirror/view";
import { defaultKeymap, history, historyKeymap, indentWithTab } from "@codemirror/commands";
import { searchKeymap, highlightSelectionMatches } from "@codemirror/search";
import { bracketMatching, foldGutter, foldKeymap, indentOnInput, indentUnit, syntaxHighlighting, HighlightStyle, StreamLanguage } from "@codemirror/language";
import { closeBrackets, closeBracketsKeymap } from "@codemirror/autocomplete";
import { tags as t } from "@lezer/highlight";
import { rust } from "@codemirror/lang-rust";
import { cpp } from "@codemirror/lang-cpp";
import { python } from "@codemirror/lang-python";
import { json } from "@codemirror/lang-json";
import { markdown } from "@codemirror/lang-markdown";
import { toml } from "@codemirror/legacy-modes/mode/toml";
import { api } from "./api";

export interface Tab {
  path: string;
  state: EditorState;
  /** Text as last saved (or loaded) */
  saved: string;
  modified: number | null;
  readonly: string | null;
  dirty: boolean;
}

export function languageName(path: string): string {
  const ext = path.split(".").pop()?.toLowerCase() ?? "";
  return (
    { rs: "Rust", toml: "TOML", cu: "CUDA", cuh: "CUDA", c: "C", h: "C", cpp: "C++", hpp: "C++", py: "Python", json: "JSON", md: "Markdown", lock: "TOML" } as Record<string, string>
  )[ext] ?? "Plain text";
}

function language(path: string): Extension {
  const ext = path.split(".").pop()?.toLowerCase() ?? "";
  switch (ext) {
    case "rs":
      return rust();
    case "cu":
    case "cuh":
    case "c":
    case "h":
    case "cpp":
    case "hpp":
      return cpp();
    case "py":
      return python();
    case "json":
      return json();
    case "md":
      return markdown();
    case "toml":
    case "lock":
      return StreamLanguage.define(toml);
    default:
      return [];
  }
}

// Colors come from CSS variables (app.css), so the editor follows the app's light and dark theme
const highlight = HighlightStyle.define([
  { tag: [t.keyword, t.modifier, t.controlKeyword, t.operatorKeyword, t.definitionKeyword], color: "var(--syn-keyword)" },
  { tag: [t.typeName, t.className, t.namespace, t.standard(t.typeName)], color: "var(--syn-type)" },
  { tag: [t.function(t.variableName), t.function(t.propertyName), t.macroName], color: "var(--syn-function)" },
  { tag: [t.string, t.special(t.string), t.character, t.regexp], color: "var(--syn-string)" },
  { tag: [t.number, t.bool, t.atom, t.null], color: "var(--syn-number)" },
  { tag: [t.comment, t.lineComment, t.blockComment, t.docComment], color: "var(--syn-comment)", fontStyle: "italic" },
  { tag: [t.propertyName, t.attributeName, t.labelName], color: "var(--syn-property)" },
  { tag: [t.heading, t.strong], color: "var(--syn-keyword)", fontWeight: "600" },
  { tag: [t.meta, t.annotation, t.processingInstruction], color: "var(--syn-meta)" },
  { tag: [t.punctuation, t.bracket, t.operator], color: "var(--ink-2)" },
  { tag: t.invalid, color: "var(--red)" },
]);

const theme = EditorView.theme({
  "&": { height: "100%", backgroundColor: "var(--sunken)", color: "var(--ink)", fontSize: "13px" },
  ".cm-scroller": { fontFamily: "var(--mono)", lineHeight: "1.55", fontVariantLigatures: "none" },
  ".cm-content": { caretColor: "var(--ink)", padding: "8px 0" },
  ".cm-cursor, .cm-dropCursor": { borderLeftColor: "var(--ink)" },
  "&.cm-focused": { outline: "none" },
  "&.cm-focused .cm-selectionBackground, .cm-selectionBackground, ::selection": { backgroundColor: "var(--syn-selection) !important" },
  ".cm-gutters": { backgroundColor: "var(--sunken)", color: "var(--faint)", border: "none", borderRight: "1px solid var(--line)" },
  ".cm-activeLine": { backgroundColor: "var(--syn-active-line)" },
  ".cm-activeLineGutter": { backgroundColor: "var(--syn-active-line)", color: "var(--ink-2)" },
  ".cm-selectionMatch": { backgroundColor: "var(--syn-match)" },
  ".cm-matchingBracket": { backgroundColor: "var(--syn-match)", outline: "1px solid var(--line-strong)" },
  ".cm-searchMatch": { backgroundColor: "var(--amber-soft)", outline: "1px solid var(--amber)" },
  ".cm-searchMatch.cm-searchMatch-selected": { backgroundColor: "var(--amber)", color: "var(--button-ink)" },
  ".cm-panels": { backgroundColor: "var(--surface)", color: "var(--ink)", borderTop: "1px solid var(--line)" },
  ".cm-panels input, .cm-panels button": { fontFamily: "var(--font)", fontSize: "13px" },
  ".cm-textfield": { background: "var(--sunken)", border: "1px solid var(--line)", borderRadius: "4px", color: "var(--ink)" },
  ".cm-button": { backgroundImage: "none", background: "transparent", border: "1px solid var(--line-strong)", borderRadius: "4px", color: "var(--ink)" },
  ".cm-foldPlaceholder": { background: "var(--raised)", border: "1px solid var(--line)", color: "var(--muted)" },
  ".cm-tooltip": { background: "var(--raised)", border: "1px solid var(--line-strong)", color: "var(--ink)" },
});

/** Set by the page: called on every editor update (edits, cursor moves) and on Ctrl+S */
export const hooks: { onUpdate: (path: string, state: EditorState, docChanged: boolean) => void; onSave: (path: string) => void } = {
  onUpdate: () => {},
  onSave: () => {},
};

function newState(path: string, text: string, readonly: boolean): EditorState {
  return EditorState.create({
    doc: text,
    extensions: [
      lineNumbers(),
      foldGutter(),
      highlightSpecialChars(),
      history(),
      drawSelection(),
      dropCursor(),
      EditorState.allowMultipleSelections.of(true),
      indentOnInput(),
      indentUnit.of("    "),
      bracketMatching(),
      closeBrackets(),
      rectangularSelection(),
      crosshairCursor(),
      highlightActiveLine(),
      highlightActiveLineGutter(),
      highlightSelectionMatches(),
      syntaxHighlighting(highlight),
      theme,
      language(path),
      EditorState.readOnly.of(readonly),
      keymap.of([
        { key: "Mod-s", preventDefault: true, run: () => (hooks.onSave(path), true) },
        indentWithTab,
        ...closeBracketsKeymap,
        ...defaultKeymap,
        ...searchKeymap,
        ...historyKeymap,
        ...foldKeymap,
      ]),
      EditorView.updateListener.of((u) => {
        if (u.docChanged || u.selectionSet) hooks.onUpdate(path, u.state, u.docChanged);
      }),
    ],
  });
}

class CodeState {
  tabs = $state.raw<Tab[]>([]);
  active = $state<string | null>(null);
  /** Folders open in the tree */
  expanded = $state<string[]>([""]);

  tab(path: string | null) {
    return this.tabs.find((t) => t.path === path);
  }

  get dirtyCount() {
    return this.tabs.filter((t) => t.dirty).length;
  }

  /** Opens a file (or switches to it if open) */
  async open(path: string): Promise<Tab> {
    const open = this.tab(path);
    if (open) {
      this.active = path;
      return open;
    }
    const f = await api.fsRead(path);
    const tab: Tab = { path, state: newState(path, f.text, !!f.readonly), saved: f.text, modified: f.modified, readonly: f.readonly, dirty: false };
    this.tabs = [...this.tabs, tab];
    this.active = path;
    return tab;
  }

  update(path: string, patch: Partial<Tab>) {
    this.tabs = this.tabs.map((t) => (t.path === path ? { ...t, ...patch } : t));
  }

  /** Re-reads a file from disk, dropping unsaved edits */
  async reload(path: string) {
    const f = await api.fsRead(path);
    this.update(path, { state: newState(path, f.text, !!f.readonly), saved: f.text, modified: f.modified, readonly: f.readonly, dirty: false });
  }

  close(path: string) {
    const i = this.tabs.findIndex((t) => t.path === path);
    this.tabs = this.tabs.filter((t) => t.path !== path);
    if (this.active === path) this.active = this.tabs[Math.min(i, this.tabs.length - 1)]?.path ?? null;
  }

  /** A file or folder was renamed or deleted: follow it in the open tabs */
  moved(from: string, to: string | null) {
    const hit = (p: string) => p === from || p.startsWith(from + "/");
    for (const t of this.tabs.filter((t) => hit(t.path))) {
      if (to == null) this.close(t.path);
      else {
        const np = to + t.path.slice(from.length);
        this.update(t.path, { path: np, state: newState(np, t.state.doc.toString(), !!t.readonly) });
        if (this.active === t.path) this.active = np;
      }
    }
  }
}

export const code = new CodeState();
