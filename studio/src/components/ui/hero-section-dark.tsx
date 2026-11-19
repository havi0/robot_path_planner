/**
 * HeroSection (dark) - pill title, gradient headline, spinning-border CTA, animated
 * perspective "retro grid" floor and a framed preview at the bottom.
 * Adapted from the shadcn-style "hero-section-dark" block for this project: relative
 * imports and clsx instead of "@/lib/utils" cn, dark-only NEXUS styling, router-friendly
 * click handlers instead of plain links, and a `preview` slot (the live 3D simulation)
 * instead of a stock dashboard screenshot.
 */
import clsx from "clsx";
import { ChevronRight } from "lucide-react";
import * as React from "react";

interface GridOptions {
  angle?: number;
  cellSize?: number;
  opacity?: number;
  lineColor?: string;
}

interface HeroSectionProps extends Omit<React.HTMLAttributes<HTMLDivElement>, "title"> {
  title?: React.ReactNode;
  onTitleClick?: () => void;
  subtitle?: { regular: string; gradient: string };
  description?: React.ReactNode;
  ctaText?: string;
  onCtaClick?: () => void;
  /** Extra actions rendered next to the main CTA. */
  secondaryActions?: React.ReactNode;
  /** Content under the description (e.g. a metadata row). */
  meta?: React.ReactNode;
  /** Framed preview under the hero (replaces the original bottomImage). */
  preview?: React.ReactNode;
  gridOptions?: GridOptions;
}

const RetroGrid = ({ angle = 65, cellSize = 60, opacity = 0.5, lineColor = "#2a2a35" }: GridOptions) => {
  const gridStyles = {
    "--grid-angle": `${angle}deg`,
    "--cell-size": `${cellSize}px`,
    "--grid-opacity": opacity,
    "--grid-line": lineColor,
  } as React.CSSProperties;
  return (
    <div className="pointer-events-none absolute size-full overflow-hidden opacity-[var(--grid-opacity)] [perspective:200px]" style={gridStyles} aria-hidden>
      <div className="absolute inset-0 [transform:rotateX(var(--grid-angle))]">
        <div className="animate-grid [background-image:linear-gradient(to_right,var(--grid-line)_1px,transparent_0),linear-gradient(to_bottom,var(--grid-line)_1px,transparent_0)] [background-repeat:repeat] [background-size:var(--cell-size)_var(--cell-size)] [height:300vh] [inset:0%_0px] [margin-left:-200%] [transform-origin:100%_0_0] [width:600vw]" />
      </div>
      <div className="absolute inset-0 bg-gradient-to-t from-[#0a0b0f] to-transparent to-90%" />
    </div>
  );
};

const HeroSection = React.forwardRef<HTMLDivElement, HeroSectionProps>(
  ({ className, title = "Welcome", onTitleClick, subtitle = { regular: "", gradient: "" }, description, ctaText = "Get started",
    onCtaClick, secondaryActions, meta, preview, gridOptions, ...props }, ref) => (
    <div className={clsx("relative overflow-hidden", className)} ref={ref} {...props}>
      <div className="pointer-events-none absolute inset-x-0 top-0 z-0 h-[760px] bg-purple-950/10 bg-[radial-gradient(ellipse_20%_80%_at_50%_-20%,rgba(120,119,198,0.3),rgba(255,255,255,0))]" />
      <section className="relative z-[1] mx-auto max-w-full">
        <div className="absolute inset-x-0 top-0 h-[760px]"><RetroGrid {...gridOptions} /></div>
        <div className="relative z-10 mx-auto max-w-screen-xl gap-12 px-4 pb-8 pt-24 md:px-8 md:pt-28">
          <div className="mx-auto max-w-3xl space-y-5 text-center">
            <h1>
              <button type="button" onClick={onTitleClick}
                className="group mx-auto w-fit rounded-3xl border-[2px] border-white/5 bg-gradient-to-tr from-zinc-300/5 via-gray-400/5 to-transparent px-5 py-2 text-sm text-gray-400 transition-colors hover:text-gray-200">
                {title}
                <ChevronRight className="ml-2 inline h-4 w-4 duration-300 group-hover:translate-x-1" />
              </button>
            </h1>
            <h2 className="mx-auto bg-[linear-gradient(180deg,_#FFF_0%,_rgba(255,_255,_255,_0.00)_202.08%)] bg-clip-text text-4xl font-semibold tracking-tighter text-transparent md:text-6xl">
              {subtitle.regular}
              <span className="bg-gradient-to-r from-purple-300 to-orange-200 bg-clip-text text-transparent">{subtitle.gradient}</span>
            </h2>
            {description && <p className="mx-auto max-w-2xl text-[15px] leading-relaxed text-gray-300">{description}</p>}
            <div className="items-center justify-center gap-x-3 space-y-3 pt-2 sm:flex sm:space-y-0">
              <span className="relative inline-block overflow-hidden rounded-full p-[1.5px]">
                <span className="absolute inset-[-1000%] animate-[spin_2s_linear_infinite] bg-[conic-gradient(from_90deg_at_50%_50%,#E2CBFF_0%,#393BB2_50%,#E2CBFF_100%)]" />
                <span className="inline-flex h-full w-full items-center justify-center rounded-full bg-gray-950 text-xs font-medium backdrop-blur-3xl">
                  <button type="button" onClick={onCtaClick}
                    className="group inline-flex w-full items-center justify-center rounded-full border-[1px] border-white/10 bg-gradient-to-tr from-zinc-300/5 via-purple-400/20 to-transparent px-10 py-4 text-center text-[14px] text-white transition-all hover:from-zinc-300/10 hover:via-purple-400/30 sm:w-auto">
                    {ctaText}
                  </button>
                </span>
              </span>
              {secondaryActions}
            </div>
            {meta}
          </div>
          {preview && <div className="relative z-10 mx-0 mt-20 md:mx-10 md:mt-24">{preview}</div>}
        </div>
      </section>
    </div>
  ),
);
HeroSection.displayName = "HeroSection";

export { HeroSection, type HeroSectionProps };
