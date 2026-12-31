import { useEffect, useRef } from 'react';
import { coachVoice } from '../coachTts';

export type CoachMood = 'neutral' | 'excited' | 'thinking' | 'warning' | 'locked';

export interface CoachMessage {
  mood: CoachMood;
  headline: string;
  body: string;
  badgeText?: string;
  badgeColor?: string;
  actionLabel?: string;
  onAction?: () => void;
}

interface CoachBannerProps {
  message: CoachMessage;
  ttsEnabled: boolean;
  onToggleTts: (on: boolean) => void;
}

function moodRail(mood: CoachMood): { color: string; code: string } {
  switch (mood) {
    case 'excited':
      return { color: '#e59a38', code: 'BEST' };
    case 'warning':
      return { color: '#ef4444', code: 'WARN' };
    case 'locked':
      return { color: '#64748b', code: 'LOCK' };
    case 'thinking':
      return { color: '#38bdf8', code: 'HINT' };
    default:
      return { color: '#e59a38', code: 'NOTE' };
  }
}

export function CoachBanner({ message, ttsEnabled, onToggleTts }: CoachBannerProps) {
  const lastSpokenRef = useRef<string>('');
  const rail = moodRail(message.mood);
  const accentColor = message.badgeColor || rail.color;

  useEffect(() => {
    const combined = `${message.headline}. ${message.body}`;
    if (ttsEnabled && combined !== lastSpokenRef.current && message.mood !== 'locked') {
      lastSpokenRef.current = combined;
      coachVoice.speak(combined);
    }
  }, [message.headline, message.body, message.mood, ttsEnabled]);

  return (
    <div className="border-b border-line bg-sunken px-3 py-2.5">
      <div
        className="rounded-md border border-line bg-surface px-3 py-2.5 text-ink"
        style={{ borderLeftWidth: '3px', borderLeftColor: accentColor }}
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-1.5">
            <span className="font-mono text-2xs font-bold tracking-widest text-ink-3 uppercase">
              Studio Coach
            </span>
            {message.badgeText && (
              <span
                className="shrink-0 rounded-[3px] px-1.5 py-0.5 font-mono text-[10px] font-extrabold text-white"
                style={{ backgroundColor: accentColor }}
              >
                {message.badgeText}
              </span>
            )}
          </div>

          <div className="flex shrink-0 items-center gap-1">
            <button
              type="button"
              onClick={() => coachVoice.speak(`${message.headline}. ${message.body}`, true)}
              title="Read coach note aloud"
              aria-label="Read coach note aloud"
              className="rounded-[4px] border border-line bg-sunken px-1.5 py-0.5 font-mono text-2xs font-bold text-ink-2 transition hover:border-accent hover:text-ink"
            >
              ▶
            </button>
            <button
              type="button"
              onClick={() => onToggleTts(!ttsEnabled)}
              title={ttsEnabled ? 'Disable automatic voice coach' : 'Enable automatic voice coach'}
              aria-label={
                ttsEnabled ? 'Disable automatic voice coach' : 'Enable automatic voice coach'
              }
              className={`rounded-[4px] px-1.5 py-0.5 font-mono text-2xs font-bold transition ${
                ttsEnabled
                  ? 'bg-accent text-on-accent'
                  : 'border border-line bg-sunken text-ink-2 hover:border-line-strong hover:text-ink'
              }`}
            >
              {ttsEnabled ? 'TTS On' : 'TTS'}
            </button>
          </div>
        </div>

        <div className="mt-1 text-xs font-extrabold leading-snug text-ink">
          {message.headline}
        </div>

        <p className="mt-0.5 text-xs leading-snug font-medium text-ink-2">
          {message.body}
        </p>

        {message.actionLabel && message.onAction && (
          <button
            type="button"
            onClick={message.onAction}
            className="btn-primary mt-2 px-2.5 py-1 text-2xs"
          >
            {message.actionLabel}
          </button>
        )}
      </div>
    </div>
  );
}
