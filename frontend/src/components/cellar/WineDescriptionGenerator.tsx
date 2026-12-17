"use client";

import { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { ChevronDown } from "lucide-react";

import DescriptionActionButton from "@/components/cellar/DescriptionActionButton";
import { CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { generateWineDescription } from "@/lib/api";

interface WineDescriptionGeneratorProps {
  wineId: number;
  initialDescription: string | null;
}

export default function WineDescriptionGenerator({ wineId, initialDescription }: WineDescriptionGeneratorProps) {
  const router = useRouter();
  const pending = useRef(false);
  const [description, setDescription] = useState(initialDescription);
  const [isExpanded, setIsExpanded] = useState(false);
  const [isGenerating, setIsGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [unavailable, setUnavailable] = useState(false);

  useEffect(() => {
    setDescription(initialDescription);
  }, [initialDescription]);

  async function handleGenerate() {
    if (pending.current) return;
    pending.current = true;
    setIsGenerating(true);
    setError(null);
    setUnavailable(false);
    try {
      const result = await generateWineDescription(wineId);
      if (result.error === "insufficient_context") {
        setUnavailable(true);
        return;
      }
      if (!result.success || !result.description) throw new Error("No description returned");
      setDescription(result.description);
      setIsExpanded(true);
      router.refresh();
    } catch {
      setError("Could not generate the wine description. Any previous description has been kept. Please retry.");
    } finally {
      pending.current = false;
      setIsGenerating(false);
    }
  }

  return (
    <>
      <CardHeader className="pb-3">
        <div className="flex items-center justify-between gap-2">
          <CardTitle className="type-section-title text-foreground">About this wine</CardTitle>
          <DescriptionActionButton subject="wine" description={description} isGenerating={isGenerating} onClick={handleGenerate} />
        </div>
      </CardHeader>
      <CardContent>
        {description ? (
          <details
            className="group max-w-[76ch]"
            open={isExpanded}
            onToggle={(event) => setIsExpanded(event.currentTarget.open)}
          >
            <summary className="cursor-pointer list-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
              <span className="line-clamp-3 text-sm leading-relaxed text-foreground group-open:hidden">{description}</span>
              <span className="mt-2 flex items-center justify-between gap-3 text-sm font-semibold text-primary">
                <span className="group-open:hidden">Read full description</span>
                <span className="hidden group-open:inline">Hide full description</span>
                <ChevronDown className="size-4 transition-transform group-open:rotate-180" aria-hidden="true" />
              </span>
            </summary>
            <p className="mt-3 text-sm leading-relaxed text-foreground">{description}</p>
          </details>
        ) : (
          <p className="text-sm text-muted-foreground">No description available yet.</p>
        )}
        {error && <p role="alert" className="type-caption mt-2 text-destructive">{error}</p>}
        {unavailable && <p role="status" className="type-caption mt-2 text-muted-foreground">Not enough information is available to describe this wine.</p>}
      </CardContent>
    </>
  );
}
