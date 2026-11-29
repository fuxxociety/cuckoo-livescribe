// Names: the Whisper prompt for a campaign, transcript labels, and the name of
// an auto-created scribe channel.

// Whisper reads only the last ~223 tokens of its prompt, so the most
// important names go last and the list is capped. About 3 characters a token.
const CHARS_PER_TOKEN = 3;
const NAME_TOKENS = 150;
const NAME_BUDGET = NAME_TOKENS * CHARS_PER_TOKEN;
export const PROMPT_CONTEXT_CHARS = 200; // the speaker's own last words, as today

/** The names of a persona or NPC entry: "Percival/Percy" -> ["Percival", "Percy"]. */
export function aliases(entry) {
  return String(entry ?? '')
    .split('/')
    .map((a) => a.trim())
    .filter(Boolean);
}

/** The name a persona or NPC goes by in transcripts: its alias with the most letters (the first, on a tie). */
export function fullName(entry) {
  const letters = (s) => (s.match(/\p{L}/gu) ?? []).length;
  return aliases(entry).reduce((best, a) => (letters(a) > letters(best) ? a : best), aliases(entry)[0] ?? '');
}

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
  for (const p of campaign.personas) for (const a of aliases(p.name)) add(a);
  for (const n of campaign.npcs) for (const a of aliases(n)) add(a);
  const listed = ordered.length;
  // Then names learned from 📝 corrections, most corrected first: the first to go when there's no room.
  for (const w of campaign.vocabulary ?? []) add(w);
  const kept = [];
  let used = 0;
  const dropped = [];
  ordered.forEach((n, i) => {
    const cost = n.length + 2;
    if (used + cost > NAME_BUDGET) {
      if (i < listed) dropped.push(n); // only names someone set are reported
    } else {
      kept.push(n);
      used += cost;
    }
  });
  return { names: kept.reverse(), dropped };
}

// Capitalized words that aren't names, so a correction like "yeah" -> "Yes"
// teaches nothing. Lower case.
const COMMON_WORDS = new Set(
  `a about above after again all also am an and any are as at back be because been before being below but by
  can could did do does doing done down each few for from further get go goes going gone got had has have having
  he her here hers him his how i if in into is it its itself just let like maybe me more most my no nor not now
  of off oh ok okay on once only or other our ours out over own please really right same she should so some still
  such than thank thanks that the their theirs them then there these they this those through to too under until
  up us very was we well were what when where which while who whom why will with would yeah yes yep yup you your
  yours hey hi hello sure wait what's that's it's i'm i'll i've i'd you're we're they're don't can't won't didn't
  isn't aren't wasn't let's alright anyway actually also another everyone everything nothing something someone
  first second third next last one two three four five six seven eight nine ten good great nice cool fine sorry
  look listen come see know think want need make take give tell say said says guys guy man dude god gods oh
  mr mrs ms miss sir madam lord lady king queen captain master mister dm npc ooc pc hp ac dc xp d20 dungeon dragons
  monday tuesday wednesday thursday friday saturday sunday january february march april may june july august
  september october november december discord roll rolled rolling natural nat advantage disadvantage`.split(/\s+/),
);

/**
 * The names a 📝 correction taught: capitalized words in the corrected text
 * that the original didn't have as written ("Boring" -> "Borin", "vallaki"
 * -> "Vallaki"). Common words and short all-caps words (DM, OOC) don't count.
 */
export function correctedNames(before, after) {
  const words = (s) => (String(s ?? '').match(/\p{L}[\p{L}'’-]*/gu) ?? []).map((w) => w.replace(/['’]s$/u, '').replace(/['’-]+$/u, ''));
  const had = new Map();
  for (const w of words(before)) had.set(w, (had.get(w) ?? 0) + 1);
  const out = [];
  for (const w of words(after)) {
    if (had.get(w)) {
      had.set(w, had.get(w) - 1);
      continue;
    }
    const lower = w.toLocaleLowerCase('en-US');
    if (!/^\p{Lu}/u.test(w) || w.length < 2 || COMMON_WORDS.has(lower)) continue;
    if (w.length <= 3 && w === w.toLocaleUpperCase('en-US')) continue; // DM, OOC, HP
    if (!out.some((x) => x.toLocaleLowerCase('en-US') === lower)) out.push(w);
  }
  return out;
}

/** The Whisper prompt for one line: free prompt, names, the speaker's last words. */
export function buildPrompt(campaign, lastText = '') {
  const { names } = promptNames(campaign);
  return [campaign.prompt, names.length ? `Names: ${names.join(', ')}.` : '', lastText]
    .filter(Boolean)
    .join(' ');
}

// "DM" at either end of a display name, as its own word, with the separators
// next to it: "Mira_DM", "DM Mira", "Mira (DM)". Digits aren't separators.
const DM_PREFIX = /^[^\p{L}\p{N}]*DM(?![\p{L}\p{N}])[^\p{L}\p{N}]*/u;
const DM_SUFFIX = /[^\p{L}\p{N}]*(?<![\p{L}\p{N}])DM[^\p{L}\p{N}]*$/u;

/**
 * A DM's transcript label: "DM", or with co-DMs their display name plus
 * "-DM". A "DM" the name already carries is replaced, separator and all:
 * "Mira_DM" -> "Mira-DM", not "Mira_DM-DM".
 */
export function dmLabel(campaign, displayName) {
  if (campaign.dms.length < 2) return 'DM';
  const name = String(displayName ?? '').trim();
  const base = name.replace(DM_PREFIX, '').replace(DM_SUFFIX, '');
  return base ? `${base}-DM` : name || 'DM';
}

/**
 * Who a speaker is in a campaign's transcript, and whether their lines are
 * kept (DMs, players and appointed admins; everyone else is a guest).
 * `displayName` is their Discord name, for anyone without a character, and
 * tells DMs apart when a campaign has several.
 */
export function speakerLabel(campaign, userId, displayName, appointedAdmin = false) {
  if (campaign.dms.includes(userId)) return { label: dmLabel(campaign, displayName), retain: true };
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
