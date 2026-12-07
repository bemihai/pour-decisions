"use client";

import { Loader2, Sparkles } from "lucide-react";

import { Button } from "@/components/ui/button";

interface DescriptionActionButtonProps {
  subject: string;
  description: string | null;
  isGenerating: boolean;
  onClick: () => void;
}

export default function DescriptionActionButton({
  subject,
  description,
  isGenerating,
  onClick,
}: DescriptionActionButtonProps) {
  const action = description ? "Regenerate" : "Generate";
  const label = isGenerating ? `Generating ${subject} description` : `${action} ${subject} description`;
  return (
    <Button
      type="button"
      variant="outline"
      size="icon-sm"
      onClick={onClick}
      disabled={isGenerating}
      aria-label={label}
      aria-busy={isGenerating}
      title={label}
    >
      {isGenerating ? <Loader2 className="size-4 animate-spin" aria-hidden="true" /> : <Sparkles className="size-4" aria-hidden="true" />}
    </Button>
  );
}
