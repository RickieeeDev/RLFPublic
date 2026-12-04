<script lang="ts">
  // One config key: its input, unit, help, and whether it's set or left at the default
  import type { Json } from "../lib/api";
  import type { Field } from "../lib/schema";

  interface Props {
    field: Field;
    value: Json;
    /** The key is in the file (else the default applies) */
    set: boolean;
    onchange: (v: Json) => void;
    onreset: () => void;
  }

  let { field, value, set, onchange, onreset }: Props = $props();

  const id = `f-${Math.random().toString(36).slice(2)}`;

  function list(v: Json): string {
    return Array.isArray(v) ? v.join(", ") : "";
  }

  function parseInts(s: string): number[] | null {
    const parts = s.split(/[\s,]+/).filter(Boolean).map(Number);
    return parts.every((n) => Number.isInteger(n) && n > 0) ? parts : null;
  }

  let draft = $state<string | null>(null);

  function numberInput(e: Event) {
    const s = (e.target as HTMLInputElement).value.trim();
    if (s === "") {
      // Empty: back to the default (nullable keys have no value at all)
      onreset();
      return;
    }
    const n = Number(s);
    if (!Number.isFinite(n)) return;
    onchange(field.kind === "int" ? Math.round(n) : n);
  }

  const showDefault = $derived(
    field.default === null || field.default === "" ? "none" : Array.isArray(field.default) ? `[${field.default.join(", ")}]` : String(field.default),
  );
</script>

<div class="field" class:set class:bool={field.kind === "bool"}>
  <div class="label-row">
    {#if field.kind === "bool"}
      <input {id} type="checkbox" checked={value === true} onchange={(e) => onchange((e.target as HTMLInputElement).checked)} />
    {/if}
    <label for={id}>{field.label}</label>
    {#if set}
      <button class="reset ghost small" onclick={onreset} title="Remove from the file: the default ({showDefault}) applies">Use default</button>
    {/if}
  </div>
  {#if field.kind !== "bool"}
    <div class="input-row">
      {#if field.kind === "int" || field.kind === "float"}
        <input
          {id}
          type="number"
          value={value ?? ""}
          placeholder={field.default == null ? "none" : String(field.default)}
          min={field.min}
          max={field.max}
          step={field.step ?? (field.kind === "int" ? 1 : "any")}
          oninput={numberInput}
        />
      {:else if field.kind === "select"}
        <select {id} value={String(value)} onchange={(e) => onchange((e.target as HTMLSelectElement).value)}>
          {#each field.options ?? [] as o}<option value={o}>{o}</option>{/each}
        </select>
      {:else if field.kind === "ints"}
        <input
          {id}
          class="wide"
          value={draft ?? list(value)}
          oninput={(e) => {
            draft = (e.target as HTMLInputElement).value;
            const v = parseInts(draft);
            if (v && v.length) onchange(v);
          }}
          onblur={() => (draft = null)}
          class:bad={draft != null && !parseInts(draft)?.length}
        />
        {#if Array.isArray(value) && value.length}
          <span class="faint small">{value.length} layers</span>
        {/if}
      {:else if field.kind === "strings"}
        <input
          {id}
          class="wide"
          value={draft ?? list(value)}
          oninput={(e) => {
            draft = (e.target as HTMLInputElement).value;
            onchange(draft.split(",").map((s) => s.trim()).filter(Boolean));
          }}
          onblur={() => (draft = null)}
        />
      {:else}
        <input {id} class="wide" class:mono={field.kind === "path"} value={String(value ?? "")} oninput={(e) => onchange((e.target as HTMLInputElement).value)} />
      {/if}
      {#if field.unit}<span class="unit">{field.unit}</span>{/if}
    </div>
  {/if}
  {#if field.help}<p class="help">{field.help}</p>{/if}
</div>

<style>
  .field {
    display: flex;
    flex-direction: column;
    gap: 0.3rem;
    padding: 0.55rem 0;
  }
  .label-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    min-height: 1.6rem;
  }
  label {
    font-weight: 500;
    color: var(--ink-2);
  }
  .set label {
    color: var(--ink);
  }
  /* A set key is marked with a short ink tick, so defaults and choices read apart at a glance */
  .set .label-row::before {
    content: "";
    width: 3px;
    height: 0.95rem;
    background: var(--ink-2);
    border-radius: 2px;
    margin-left: -0.75rem;
    margin-right: calc(0.25rem - 3px);
  }
  .bool.set .label-row::before {
    margin-right: 0.05rem;
  }
  .reset {
    margin-left: auto;
    color: var(--faint);
    padding: 0 0.4rem;
  }
  .reset:hover {
    color: var(--ink);
  }
  .input-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
  }
  input[type="number"] {
    width: 9.5rem;
  }
  .wide {
    width: 100%;
    max-width: 24rem;
  }
  .mono {
    font-family: var(--mono);
    font-size: 0.87rem;
  }
  .bad {
    border-color: var(--red);
  }
  .unit {
    color: var(--muted);
    font-size: 0.9rem;
  }
  .help {
    color: var(--muted);
    font-size: 0.87rem;
    max-width: 40rem;
  }
  .bool .help {
    padding-left: 1.5rem;
  }
</style>
