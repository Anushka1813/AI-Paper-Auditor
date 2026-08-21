import React, { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import { Check, Copy } from "lucide-react";

interface MarkdownRendererProps {
  content: string;
  className?: string;
}

export const MarkdownRenderer: React.FC<MarkdownRendererProps> = ({ content, className = "" }) => {
  const [copiedCodeIndex, setCopiedCodeIndex] = useState<string | null>(null);

  const handleCopyCode = (codeText: string, index: string) => {
    navigator.clipboard.writeText(codeText);
    setCopiedCodeIndex(index);
    setTimeout(() => setCopiedCodeIndex(null), 2000);
  };

  return (
    <div className={`markdown-body max-w-none text-slate-700 ${className}`}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={{
          h1: ({ children, ...props }) => (
            <h1 {...props} className="text-xl sm:text-2xl font-bold text-slate-900 mt-6 mb-3 pb-2 border-b border-slate-200 tracking-tight">
              {children}
            </h1>
          ),
          h2: ({ children, ...props }) => (
            <h2 {...props} className="text-base sm:text-lg font-bold text-indigo-900 mt-5 mb-2.5 tracking-tight flex items-center gap-2">
              <span className="w-1.5 h-4 bg-indigo-600 rounded-full inline-block"></span>
              {children}
            </h2>
          ),
          h3: ({ children, ...props }) => (
            <h3 {...props} className="text-sm sm:text-base font-bold text-slate-800 mt-4 mb-2 flex items-center gap-1.5">
              <span className="inline-block w-2 h-2 rounded-full bg-indigo-500"></span>
              {children}
            </h3>
          ),
          h4: ({ children, ...props }) => (
            <h4 {...props} className="text-xs sm:text-sm font-semibold text-slate-800 mt-3 mb-1">
              {children}
            </h4>
          ),
          p: ({ children, ...props }) => (
            <p {...props} className="text-slate-700 leading-relaxed my-2 text-sm">
              {children}
            </p>
          ),
          ul: ({ children, ...props }) => (
            <ul {...props} className="my-2.5 space-y-1.5 list-none pl-1">
              {children}
            </ul>
          ),
          ol: ({ children, ...props }) => (
            <ol {...props} className="my-2.5 space-y-1.5 list-decimal list-inside text-slate-700 text-sm">
              {children}
            </ol>
          ),
          li: ({ children, ...props }) => (
            <li {...props} className="text-slate-700 leading-relaxed text-sm flex items-start gap-2">
              <span className="text-indigo-600 font-bold select-none mt-0.5">•</span>
              <span className="flex-1">{children}</span>
            </li>
          ),
          strong: ({ children, ...props }) => (
            <strong {...props} className="font-semibold text-slate-900">
              {children}
            </strong>
          ),
          em: ({ children, ...props }) => (
            <em {...props} className="italic text-slate-700">
              {children}
            </em>
          ),
          blockquote: ({ children, ...props }) => (
            <blockquote
              {...props}
              className="border-l-4 border-indigo-500 pl-3.5 py-1.5 my-3 bg-indigo-50/50 rounded-r-md text-slate-700 italic text-sm"
            >
              {children}
            </blockquote>
          ),
          table: ({ children, ...props }) => (
            <div className="overflow-x-auto my-4 rounded-lg border border-slate-200 shadow-sm bg-white">
              <table {...props} className="w-full text-left text-xs sm:text-sm border-collapse">
                {children}
              </table>
            </div>
          ),
          thead: ({ children, ...props }) => (
            <thead {...props} className="bg-slate-50 border-b border-slate-200 text-xs font-semibold text-slate-700 uppercase tracking-wider">
              {children}
            </thead>
          ),
          th: ({ children, ...props }) => (
            <th {...props} className="px-3.5 py-2.5 border-r border-slate-200 last:border-r-0">
              {children}
            </th>
          ),
          tbody: ({ children, ...props }) => (
            <tbody {...props} className="divide-y divide-slate-100 bg-white">
              {children}
            </tbody>
          ),
          tr: ({ children, ...props }) => (
            <tr {...props} className="hover:bg-slate-50/80 transition-colors">
              {children}
            </tr>
          ),
          td: ({ children, ...props }) => (
            <td {...props} className="px-3.5 py-2.5 text-slate-700 border-r border-slate-100 last:border-r-0">
              {children}
            </td>
          ),
          code: ({ inline, className: codeClassName, children, ...props }: any) => {
            const isInline = inline || !codeClassName;
            const codeString = String(children).replace(/\n$/, "");
            const uniqueId = `code-${Math.random().toString(36).substring(2, 7)}`;

            if (isInline) {
              return (
                <code
                  {...props}
                  className="px-1.5 py-0.5 rounded bg-slate-100 text-indigo-700 font-mono text-xs border border-slate-200"
                >
                  {children}
                </code>
              );
            }

            return (
              <div className="relative group my-3.5 rounded-lg border border-slate-200 overflow-hidden shadow-sm bg-slate-900">
                <div className="flex items-center justify-between px-3.5 py-1.5 bg-slate-800 text-xs text-slate-300 font-mono">
                  <span>Code / Formulation</span>
                  <button
                    onClick={() => handleCopyCode(codeString, uniqueId)}
                    className="flex items-center gap-1 text-xs px-2 py-0.5 rounded bg-slate-700 hover:bg-slate-600 text-slate-200 transition-colors"
                  >
                    {copiedCodeIndex === uniqueId ? (
                      <>
                        <Check className="w-3 h-3 text-emerald-400" />
                        <span className="text-emerald-400">Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy className="w-3 h-3" />
                        <span>Copy</span>
                      </>
                    )}
                  </button>
                </div>
                <pre className="p-3.5 overflow-x-auto text-xs font-mono text-slate-100 leading-relaxed bg-slate-950">
                  <code {...props}>{children}</code>
                </pre>
              </div>
            );
          },
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
};
