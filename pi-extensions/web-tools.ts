import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

const UA =
  "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

function decodeEntities(s: string): string {
  return s
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, "$1")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&nbsp;/g, " ")
    .replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)))
    .replace(/&#x([0-9a-fA-F]+);/g, (_, h) => String.fromCharCode(parseInt(h, 16)));
}

function htmlToText(html: string): string {
  let s = html
    .replace(/<script[\s\S]*?<\/script>/gi, " ")
    .replace(/<style[\s\S]*?<\/style>/gi, " ")
    .replace(/<noscript[\s\S]*?<\/noscript>/gi, " ")
    .replace(/<svg[\s\S]*?<\/svg>/gi, " ")
    .replace(/<!--[\s\S]*?-->/g, " ")
    .replace(/<\/(p|div|li|tr|h[1-6]|section|article|br|header|footer)>/gi, "\n")
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<[^>]+>/g, " ");
  s = decodeEntities(s);
  return s
    .replace(/\r/g, "")
    .replace(/[ \t]+/g, " ")
    .replace(/\n[ \t]+/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

interface SearchHit {
  title: string;
  url: string;
  snippet: string;
}

async function searchBingRss(query: string, limit: number, signal?: AbortSignal): Promise<SearchHit[]> {
  const url = `https://www.bing.com/search?format=rss&q=${encodeURIComponent(query)}`;
  const res = await fetch(url, {
    headers: { "User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8" },
    signal: signal ?? AbortSignal.timeout(12000),
  });
  if (!res.ok) throw new Error(`Bing RSS HTTP ${res.status}`);
  const xml = await res.text();
  const hits: SearchHit[] = [];
  for (const m of xml.matchAll(/<item>([\s\S]*?)<\/item>/g)) {
    const block = m[1];
    const title = decodeEntities((block.match(/<title>([\s\S]*?)<\/title>/) || [])[1] || "").trim();
    const link = decodeEntities((block.match(/<link>([\s\S]*?)<\/link>/) || [])[1] || "").trim();
    const desc = decodeEntities((block.match(/<description>([\s\S]*?)<\/description>/) || [])[1] || "").trim();
    if (title && link) {
      hits.push({ title, url: link, snippet: desc });
      if (hits.length >= limit) break;
    }
  }
  return hits;
}

async function searchBingHtml(query: string, limit: number, signal?: AbortSignal): Promise<SearchHit[]> {
  const url = `https://www.bing.com/search?q=${encodeURIComponent(query)}`;
  const res = await fetch(url, {
    headers: { "User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8" },
    signal: signal ?? AbortSignal.timeout(12000),
  });
  if (!res.ok) throw new Error(`Bing HTML HTTP ${res.status}`);
  const html = await res.text();
  const hits: SearchHit[] = [];
  for (const m of html.matchAll(/<li class="b_algo"[\s\S]*?<\/li>/gi)) {
    const block = m[0];
    const linkM = block.match(/<h2[^>]*>[\s\S]*?<a[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/i);
    if (!linkM) continue;
    const link = decodeEntities(linkM[1]).trim();
    const title = htmlToText(linkM[2]);
    const capM = block.match(/<p[^>]*>([\s\S]*?)<\/p>/i);
    const snippet = capM ? htmlToText(capM[1]) : "";
    if (title && link.startsWith("http")) {
      hits.push({ title, url: link, snippet });
      if (hits.length >= limit) break;
    }
  }
  return hits;
}

export default function (pi: ExtensionAPI) {
  pi.registerTool({
    name: "web_search",
    label: "Web Search",
    description: "Search the internet and return top titles, URLs, and snippets.",
    parameters: Type.Object({
      query: Type.String({ description: "Search keywords" }),
      max_results: Type.Optional(
        Type.Number({ description: "Number of results (1-10, default 5)" })
      ),
    }),
    async execute(_toolCallId, params, signal) {
      const limit = Math.max(1, Math.min(10, Math.floor(params.max_results ?? 5)));
      let hits: SearchHit[] = [];
      let errMsg = "";
      try {
        hits = await searchBingRss(params.query, limit, signal);
      } catch (e: any) {
        errMsg = e?.message || String(e);
      }
      if (hits.length === 0) {
        try {
          hits = await searchBingHtml(params.query, limit, signal);
        } catch (e: any) {
          errMsg = errMsg ? `${errMsg}; ${e?.message || e}` : (e?.message || String(e));
        }
      }
      if (hits.length === 0) {
        return {
          content: [{ type: "text", text: `No search results found for "${params.query}". ${errMsg}`.trim() }],
          details: { count: 0 },
        };
      }
      const formatted = hits
        .map((h, i) => `${i + 1}. ${h.title}\n   URL: ${h.url}${h.snippet ? `\n   ${h.snippet}` : ""}`)
        .join("\n\n");
      return {
        content: [{ type: "text", text: formatted }],
        details: { count: hits.length, query: params.query },
      };
    },
  });

  pi.registerTool({
    name: "web_fetch",
    label: "Web Fetch",
    description: "Fetch a webpage URL and extract readable plain text content.",
    parameters: Type.Object({
      url: Type.String({ description: "HTTP/HTTPS URL to fetch" }),
      max_chars: Type.Optional(
        Type.Number({ description: "Max characters to return (default 4500, max 20000)" })
      ),
    }),
    async execute(_toolCallId, params, signal) {
      const rawUrl = params.url.trim();
      if (!/^https?:\/\//i.test(rawUrl)) {
        return {
          content: [{ type: "text", text: "Error: URL must start with http:// or https://" }],
          details: { ok: false },
        };
      }
      const maxChars = Math.max(500, Math.min(20000, Math.floor(params.max_chars ?? 4500)));
      let text = "";
      let source = "direct";
      try {
        const res = await fetch(rawUrl, {
          headers: { "User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8" },
          redirect: "follow",
          signal: signal ?? AbortSignal.timeout(15000),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const ctype = (res.headers.get("content-type") || "").toLowerCase();
        const body = await res.text();
        text = ctype.includes("html") ? htmlToText(body) : body.trim();
      } catch {
        text = "";
      }

      // Fallback to r.jina.ai reader for JS-rendered or blocked pages
      if (text.length < 180) {
        try {
          const jRes = await fetch(`https://r.jina.ai/${rawUrl}`, {
            headers: { "User-Agent": UA, Accept: "text/plain" },
            signal: signal ?? AbortSignal.timeout(15000),
          });
          if (jRes.ok) {
            const jText = (await jRes.text()).trim();
            if (jText.length > text.length) {
              text = jText;
              source = "jina-reader";
            }
          }
        } catch {
          // keep whatever we got
        }
      }

      if (!text) {
        return {
          content: [{ type: "text", text: `Failed to fetch readable content from ${rawUrl}` }],
          details: { ok: false, url: rawUrl },
        };
      }
      const truncated = text.length > maxChars;
      const out = truncated ? `${text.slice(0, maxChars)}\n\n[Truncated at ${maxChars} chars]` : text;
      return {
        content: [{ type: "text", text: `URL: ${rawUrl} (${source})\n\n${out}` }],
        details: { ok: true, source, chars: out.length, truncated },
      };
    },
  });
}
