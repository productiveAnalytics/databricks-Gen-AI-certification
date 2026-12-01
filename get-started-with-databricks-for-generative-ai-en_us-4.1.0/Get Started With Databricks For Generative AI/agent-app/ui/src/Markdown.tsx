import type { ReactNode } from 'react';

// Minimal, safe markdown for agent answers: paragraphs, bullet and numbered
// lists, **bold**, and `code`. Builds React elements, never raw HTML.

function inline(text: string): ReactNode[] {
  const out: ReactNode[] = [];
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0;
  let match: RegExpExecArray | null;
  let key = 0;
  while ((match = pattern.exec(text))) {
    if (match.index > last) out.push(text.slice(last, match.index));
    const token = match[0];
    if (token.startsWith('**')) out.push(<strong key={key++}>{token.slice(2, -2)}</strong>);
    else
      out.push(
        <code key={key++} className="rounded bg-muted px-1 py-0.5 font-mono text-[0.9em]">
          {token.slice(1, -1)}
        </code>,
      );
    last = match.index + token.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

type Block =
  | { kind: 'ul' | 'ol'; lines: string[] }
  | { kind: 'p'; lines: string[] }
  | { kind: 'h'; text: string };

const UL = /^\s*[-*] /;
const OL = /^\s*\d+[.)] /;

/** Split text into paragraphs, headings, and lists. A list can start right after
 * a line of text, without a blank line, as models often write it. */
function parse(text: string): Block[] {
  const blocks: Block[] = [];
  for (const raw of text.trim().split('\n')) {
    const line = raw.trimEnd();
    const last = blocks[blocks.length - 1];
    if (!line.trim()) {
      blocks.push({ kind: 'p', lines: [] });
      continue;
    }
    const heading = /^#{1,4} (.*)$/.exec(line);
    const kind = UL.test(line) ? 'ul' : OL.test(line) ? 'ol' : 'p';
    if (heading) blocks.push({ kind: 'h', text: heading[1] });
    else if (last && last.kind === kind) last.lines.push(line);
    else blocks.push({ kind, lines: [line] });
  }
  return blocks.filter((b) => b.kind === 'h' || b.lines.length > 0);
}

export function Markdown({ text }: { text: string }) {
  return (
    <div className="space-y-2 leading-relaxed">
      {parse(text).map((block, i) => {
        if (block.kind === 'h') {
          return (
            <p key={i} className="font-semibold">
              {inline(block.text)}
            </p>
          );
        }
        if (block.kind === 'ul' || block.kind === 'ol') {
          const List = block.kind;
          const marker = block.kind === 'ul' ? UL : OL;
          return (
            <List key={i} className={`${block.kind === 'ul' ? 'list-disc' : 'list-decimal'} space-y-1 pl-5`}>
              {block.lines.map((l, j) => (
                <li key={j}>{inline(l.replace(marker, ''))}</li>
              ))}
            </List>
          );
        }
        return (
          <p key={i}>
            {block.lines.map((l, j) => (
              <span key={j}>
                {j > 0 && <br />}
                {inline(l)}
              </span>
            ))}
          </p>
        );
      })}
    </div>
  );
}
