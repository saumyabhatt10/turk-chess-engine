import type { ReactNode } from 'react'

// Shared layout for the two "How it works" pages: a sticky contents
// list on wide screens, numbered sections, and figure/stat helpers.

export interface SectionInfo { id: string; title: string }

export function ExplainerLayout({ title, intro, sections, children }: {
  title: string; intro: ReactNode; sections: SectionInfo[]; children: ReactNode
}) {
  return (
    <div className="grid gap-10 lg:grid-cols-[13rem_minmax(0,1fr)]">
      <nav className="hidden lg:block">
        <div className="sticky top-20 space-y-1 text-sm">
          <p className="section-label">Contents</p>
          {sections.map((s, i) => (
            <a key={s.id} href={`#${s.id}`} className="block text-muted hover:text-ink py-0.5">
              <span className="tabular-nums text-xs mr-1.5 opacity-60">{i + 1}</span>{s.title}
            </a>
          ))}
        </div>
      </nav>
      <article className="prose-block max-w-3xl min-w-0">
        <h1 className="page-title">{title}</h1>
        <div className="text-lg text-muted">{intro}</div>
        {children}
      </article>
    </div>
  )
}

export function Section({ id, number, title, children }: { id: string; number: number; title: string; children: ReactNode }) {
  return (
    <section id={id} className="scroll-mt-20">
      <h2><span className="text-accent mr-2 tabular-nums">{number}.</span>{title}</h2>
      {children}
    </section>
  )
}

export function Figure({ title, caption, children }: { title?: string; caption?: ReactNode; children: ReactNode }) {
  return (
    <figure className="card my-5 not-prose">
      {title && <div className="font-semibold mb-3">{title}</div>}
      {children}
      {caption && <figcaption className="text-xs text-muted mt-3 leading-relaxed">{caption}</figcaption>}
    </figure>
  )
}

export function Stats({ items }: { items: [string, string][] }) {
  return (
    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 my-5">
      {items.map(([value, label]) => (
        <div key={label} className="card text-center py-4">
          <div className="text-2xl font-extrabold text-accent tabular-nums">{value}</div>
          <div className="text-xs text-muted mt-1">{label}</div>
        </div>
      ))}
    </div>
  )
}

export function Callout({ children }: { children: ReactNode }) {
  return <div className="my-5 rounded-lg border-l-4 border-accent bg-panel px-4 py-3 text-sm text-[#d6d1c8]">{children}</div>
}

export const tooltipStyle = {
  contentStyle: { background: 'var(--panel-2)', border: '1px solid var(--line)', borderRadius: 8, fontSize: 12 },
  labelStyle: { color: 'var(--muted)' },
}
export const axisTick = { fill: 'var(--muted)', fontSize: 11 }
export const SERIES = ['#81b64c', '#e6e2da', '#e0a84a', '#6fa8dc', '#d0739a']
