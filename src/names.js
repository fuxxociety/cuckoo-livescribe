// Names: the Whisper prompt for a campaign, transcript labels, and the name of
// an auto-created scribe channel.

// Whisper reads only the last ~223 tokens of its prompt, so the most
// important names go last and the list is capped. About 3 characters a token.
const CHARS_PER_TOKEN = 3;
const NAME_TOKENS = 150;
const NAME_BUDGET = NAME_TOKENS * CHARS_PER_TOKEN;
export const PROMPT_CONTEXT_CHARS = 200; // the speaker's own last words, as today

/**
 * The names a campaign's prompt carries, in prompt order: NPCs, then
 * personas, then characters (so characters are last and survive Whisper's
 * cut). Names that don't fit the budget are dropped from the front.
 * Returns { names, dropped }.
 */
export function promptNames(campaign) {
  const ordered = [];
  const seen = new Set();
  const add = (n) => {
    const key = n.toLocaleLowerCase('en-US');
    if (n && !seen.has(key)) {
      seen.add(key);
      ordered.push(n);
    }
  };
  // Added most-important first, then reversed, so the budget cuts the least important.
  for (const p of campaign.players) if (p.character) add(p.character);
  for (const p of campaign.personas) add(p.name);
  for (const n of campaign.npcs) add(n);
  const kept = [];
  let used = 0;
  const dropped = [];
  for (const n of ordered) {
    const cost = n.length + 2;
    if (used + cost > NAME_BUDGET) dropped.push(n);
    else {
      kept.push(n);
      used += cost;
    }
  }
  return { names: kept.reverse(), dropped };
}

/** The Whisper prompt for one line: free prompt, names, the speaker's last words. */
export function buildPrompt(campaign, lastText = '') {
  const { names } = promptNames(campaign);
  return [campaign.prompt, names.length ? `Names: ${names.join(', ')}.` : '', lastText]
    .filter(Boolean)
    .join(' ');
}

/**
 * Who a speaker is in a campaign's transcript, and whether their lines are
 * kept (the DM, players and appointed admins; everyone else is a guest).
 * `displayName` is their Discord name, for anyone without a character.
 */
export function speakerLabel(campaign, userId, displayName, appointedAdmin = false) {
  if (campaign.dmUserId === userId) return { label: 'DM', retain: true };
  const p = campaign.players.find((x) => x.userId === userId);
  if (p) return { label: p.character || displayName, retain: true };
  return { label: displayName, retain: appointedAdmin };
}

/**
 * A scribe channel name for a campaign: lower case, hyphens for spaces and
 * symbols, up to 100 characters; "-2", "-3"… only when the name is taken;
 * "campaign-<id>" when nothing usable is left.
 */
export function scribeChannelName(campaignName, campaignId, taken = new Set()) {
  const slug =
    campaignName
      .normalize('NFKD')
      .replace(/[̀-ͯ]/g, '')
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '')
      .slice(0, 100)
      .replace(/-+$/, '') || `campaign-${campaignId}`;
  const lower = new Set([...taken].map((t) => t.toLowerCase()));
  if (!lower.has(slug)) return slug;
  for (let n = 2; ; n++) {
    const suffix = `-${n}`;
    const name = slug.slice(0, 100 - suffix.length) + suffix;
    if (!lower.has(name)) return name;
  }
}
