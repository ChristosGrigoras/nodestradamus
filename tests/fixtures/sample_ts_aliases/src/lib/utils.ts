/**
 * Helpers imported through path aliases (@/lib/utils and @lib/utils) by
 * app.tsx, components/Button.tsx and components/Card.tsx.
 */

/** Join class names, skipping empty values. */
export function cn(...classes: Array<string | false | null | undefined>): string {
  return classes.filter(Boolean).join(" ");
}

/** ISO date (YYYY-MM-DD). */
export function formatDate(date: Date): string {
  return date.toISOString().slice(0, 10);
}
