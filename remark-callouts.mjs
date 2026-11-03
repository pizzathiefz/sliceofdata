import { visit } from "unist-util-visit";

// remarkCallouts runs before remarkBreaks, so continuation lines are still
// literal "\n" inside the text node here — the title capture must stop at
// the first newline, or a titleless callout swallows its whole body as the
// title (since \s* matches \n and .* + $ then consume the rest of the node).
const CALLOUT_RE = /^\[!(\w+)\]([+-])?[ \t]*([^\n]*)/;

// Overrides the auto-generated (capitalized-type) label for types whose
// display label isn't just Title Case of the type name.
const DEFAULT_LABELS = { tldr: "TL;DR" };

function span(className, value) {
  return {
    type: "emphasis",
    data: { hName: "span", hProperties: { className: [className] } },
    children: [{ type: "text", value }],
  };
}

export function remarkCallouts() {
  return (tree) => {
    visit(tree, "blockquote", (node) => {
      const firstChild = node.children[0];
      if (!firstChild || firstChild.type !== "paragraph") return;
      const firstText = firstChild.children[0];
      if (!firstText || firstText.type !== "text") return;

      const match = firstText.value.match(CALLOUT_RE);
      if (!match) return;

      const [, type, fold, title] = match;
      const rest = firstText.value.slice(match[0].length).replace(/^\n/, "");

      if (rest) {
        firstText.value = rest;
      } else {
        firstChild.children.shift();
        if (firstChild.children[0]?.type === "break") firstChild.children.shift();
      }

      const kind = type.toLowerCase();
      const label =
        title || DEFAULT_LABELS[kind] || type.charAt(0).toUpperCase() + type.slice(1).toLowerCase();

      // A +/- fold marker (Obsidian's foldable callout) renders as a native
      // <details>, collapsed for "-" and expanded for "+".
      node.data = node.data || {};
      node.data.hName = fold ? "details" : "div";
      node.data.hProperties = { className: ["callout", `callout-${kind}`] };
      if (fold === "+") node.data.hProperties.open = true;

      const titleChildren = fold
        ? [span("callout-fold-label", label)]
        : [{ type: "text", value: label }];

      node.children.unshift({
        type: "paragraph",
        data: { hName: fold ? "summary" : "div", hProperties: { className: ["callout-title"] } },
        children: titleChildren,
      });

      // Folded content is often long, so it also gets a collapse button at
      // the bottom (wired up in Layout.astro) to spare scrolling back up.
      if (fold) {
        node.children.push({
          type: "paragraph",
          data: {
            hName: "button",
            hProperties: { type: "button", className: ["callout-fold-close"] },
          },
          children: [span("callout-fold-label", label)],
        });
      }
    });
  };
}
