"use client";

import { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { ChevronDown } from "lucide-react";

import DescriptionActionButton from "@/components/cellar/DescriptionActionButton";
import { generateProducerDescription } from "@/lib/api";

interface ProducerDescriptionGeneratorProps {
  wineId: number;
  producerName: string;
  initialDescription: string | null;
}

export default function ProducerDescriptionGenerator({
  wineId,
  producerName,
  initialDescription,
}: ProducerDescriptionGeneratorProps) {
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
      const result = await generateProducerDescription(wineId);
      if (result.error === "insufficient_context") {
        setUnavailable(true);
        return;
      }
      if (!result.success || !result.description) throw new Error("No description returned");
      setDescription(result.description);
      setIsExpanded(true);
      router.refresh();
    } catch {
      setError("Could not generate the producer description. Any previous description has been kept. Please retry.");
    } finally {
      pending.current = false;
      setIsGenerating(false);
    }
  }

  return (
    <div className="border-t border-border first:border-t-0">
      <div className="flex items-start gap-2">
        <details
          className="group min-w-0 flex-1"
          open={isExpanded}
          onToggle={(event) => setIsExpanded(event.currentTarget.open)}
        >
          <summary className="flex cursor-pointer list-none items-center justify-between gap-3 py-4 font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
            About {producerName}
            <ChevronDown className="size-4 text-primary transition-transform group-open:rotate-180" aria-hidden="true" />
          </summary>
          <div className="pb-4">
            <p className="max-w-[76ch] text-sm leading-relaxed text-foreground">
              {description || "No producer description is available."}
            </p>
          </div>
        </details>
        <div className="mt-3">
          <DescriptionActionButton subject="producer" description={description} isGenerating={isGenerating} onClick={handleGenerate} />
        </div>
      </div>
      {error && <p role="alert" className="type-caption pb-4 text-destructive">{error}</p>}
      {unavailable && <p role="status" className="type-caption pb-4 text-muted-foreground">Not enough information is available to describe this producer.</p>}
    </div>
  );
}
