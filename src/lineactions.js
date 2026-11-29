// Deleting (❌) and editing (📝) transcript lines from Discord, the way
// Tupperbox does it: react to a line. Players act on their own lines only; the
// campaign's DMs and admins on any line. Anyone else's reaction is ignored.
//
// ❌ removes the line, from Discord and from what Cuckoo learns. In a message
// that holds several lines (packed during a burst), a player's ❌ removes just
// their lines; a DM's or admin's removes the whole message.
// 📝 sends the line in a private message; the reply there (within 10 minutes)
// replaces its text, keeping the speaker's label.
import { escapeMarkdown } from 'discord.js';
import { canManage } from './permissions.js';
import { LINE, changeMessage, reopen } from './linenames.js';
import { correctedNames } from './names.js';
import { log } from './log.js';

export const DELETE_EMOJI = '❌';
export const EDIT_EMOJI = '📝';
const EDIT_MS = 10 * 60_000;
const NOTICE_MS = 20_000;
const MAX_MESSAGE = 2000;
const md = (s) => escapeMarkdown(String(s ?? ''));
const clip = (s, n) => {
  const chars = Array.from(s);
  return chars.length > n ? `${chars.slice(0, Math.max(0, n - 1)).join('')}…` : s;
};
// The text as typed, from a posted (markdown-escaped) line.
const unescape = (s) => s.replace(/\\([\\*_`~|>#\-.:+()[\]{}!<=])/g, '$1');
const fence = (s) => `\`\`\`\n${s.replace(/```/g, '`​``')}\n\`\`\``;

/**
 * The transcript lines of a message: each content line matching session.js's
 * format, with its label prefix and text, matched to the stored line it came
 * from (null for guests' lines, or when nothing is stored).
 */
export function transcriptLines(content, rows) {
  const lines = [];
  content.split('\n').forEach((line, index) => {
    const m = line.match(LINE);
    if (m) lines.push({ index, line, prefix: m[0], text: line.slice(m[0].length), row: null });
  });
  const free = [...rows];
  for (const l of lines) {
    const k = free.findIndex((r) => md(String(r.text).trim()) === l.text || (l.text.endsWith('…') && md(String(r.text).trim()).startsWith(l.text.slice(0, -1))));
    if (k >= 0) l.row = free.splice(k, 1)[0];
  }
  // Text that doesn't match (e.g. cut short): fall back to posting order, when the counts agree.
  if (free.length && free.length === lines.filter((l) => !l.row).length) {
    for (const l of lines) if (!l.row) l.row = free.shift();
  }
  return lines;
}

export class LineActions {
  constructor({ client, db, transcriber, syncCampaign }) {
    this.client = client;
    this.db = db;
    this.transcriber = transcriber;
    this.sync = syncCampaign; // tells the worker about a campaign's new names
    this.edits = new Map(); // user id -> Map(prompt DM id -> the edit waiting for a reply), oldest first
    this.warned = new Set(); // scribe channels already told they lack Manage Messages
  }

  async #ask(fields) {
    if (!this.transcriber.open) return null;
    let timer;
    try {
      return await Promise.race([
        this.transcriber.request(fields),
        new Promise((resolve) => {
          timer = setTimeout(() => resolve(null), 30_000);
        }),
      ]);
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  }

  /**
   * Whether `user` may act on `message` at all: null if it isn't one of this
   * campaign's transcript lines or they're a guest; else { c, rows, manager,
   * known }. `rows`: the stored lines it carries; `known`: whether the
   * transcriber answered (with learning off it answers with none).
   */
  async #target(message, user) {
    const thread = message.channel;
    const c = thread?.isThread() ? this.db.campaignByScribe(thread.parentId) : null;
    if (message.author?.id !== this.client.user.id || !c || c.guildId !== message.guildId || c.scribeChannelId !== thread.parentId) return null;
    const member = await message.guild.members.fetch(user.id).catch(() => null);
    if (!member) return null;
    const manager = canManage(member, c, this.db);
    const listed = c.dms.includes(user.id) || c.players.some((p) => p.userId === user.id);
    if (!manager && !listed) return null; // guests and viewers
    const reply = await this.#ask({ type: 'message_lines', message_id: message.id });
    const rows = reply?.lines ?? [];
    // Left by an earlier campaign that used this channel: not this campaign's to change.
    if (rows.some((r) => r.campaign_id !== c.id)) return null;
    return { c, rows, manager, known: reply != null };
  }

  async #notice(message, user, text) {
    const notice = await message.reply({ content: `<@${user.id}> ${text}`, allowedMentions: { users: [user.id], repliedUser: false } }).catch(() => null);
    if (notice) setTimeout(() => notice.delete().catch(() => {}), NOTICE_MS).unref?.();
  }

  async fromReaction(emoji, message, user) {
    const t = await this.#target(message, user);
    if (!t) return;
    if (!t.known) {
      // Without the stored lines, a player's own lines can't be told apart, and
      // a DM's change would leave the learning data behind.
      if (t.manager) await this.#notice(message, user, 'The transcriber is busy or restarting; try again in a minute.');
      return;
    }
    if (!t.manager && !t.rows.some((r) => r.user_id === user.id)) return; // nothing of theirs here
    if (emoji === DELETE_EMOJI) return this.#delete(message, user, t);
    return this.#startEdit(message, user, t);
  }

  // -------------------------------------------------------------------------
  // ❌

  #delete(message, user, { c, rows, manager }) {
    return changeMessage(message.channel, message.id, async (fresh) => {
      if (!fresh) return;
      const lines = transcriptLines(fresh.content, rows);
      const mine = manager ? lines : lines.filter((l) => l.row?.user_id === user.id);
      if (!manager && !mine.length) return;
      // A DM or admin removes the whole message, whatever it holds; a player only their own lines.
      const ids = manager ? rows.map((r) => r.utterance_id) : mine.map((l) => l.row.utterance_id);
      await reopen(fresh);
      if (manager) {
        await fresh.delete();
      } else {
        const drop = new Set(mine.map((l) => l.index));
        const rest = fresh.content.split('\n').filter((_, i) => !drop.has(i));
        if (rest.some((l) => LINE.test(l))) await fresh.edit({ content: rest.join('\n'), allowedMentions: { parse: [] } });
        else await fresh.delete();
      }
      if (ids.length) {
        const reply = await this.#ask({ type: 'delete_lines', utterance_ids: ids, campaign_id: c.id });
        if (!reply) log.warn(`[lines] ${ids.length} deleted line(s) in "${c.name}" are still in the learning data (transcriber unavailable)`);
      }
      log.info(`[lines] ${user.username} deleted ${manager ? 'a message' : `${mine.length} line(s)`} in "${c.name}"`);
    });
  }

  // -------------------------------------------------------------------------
  // 📝

  async #startEdit(message, user, { c, rows, manager }) {
    const fresh = await message.channel.messages.fetch({ message: message.id, force: true }).catch(() => null);
    if (!fresh) return;
    const lines = transcriptLines(fresh.content, rows);
    const mine = manager ? lines : lines.filter((l) => l.row?.user_id === user.id);
    if (!mine.length) return;
    const own = mine.every((l) => l.row?.user_id === user.id);
    const candidates = mine.map((l) => ({
      index: l.index,
      line: l.line,
      prefix: l.prefix,
      raw: l.row ? String(l.row.text).trim() : unescape(l.text),
      utteranceId: l.row?.utterance_id ?? null,
    }));
    const intro = `📝 Editing ${own ? 'your line' : candidates.length === 1 ? 'a line' : 'lines'} in **${md(c.name)}**: ${fresh.url}\n`;
    let content;
    if (candidates.length === 1) {
      const ask = '\nReply to this message with the corrected line within 10 minutes, or `cancel`.';
      content = intro + fence(clip(candidates[0].raw, MAX_MESSAGE - intro.length - ask.length - 10)) + ask;
    } else {
      const ask = '\nReply to this message with the number, a colon and the corrected line within 10 minutes (`2: …`), or `cancel`.';
      const shown = [];
      let used = intro.length + ask.length + 40;
      for (const [i, x] of candidates.entries()) {
        const row = `**${i + 1}.** ${x.prefix}${md(clip(x.raw, 150))}`;
        if (used + row.length + 1 > MAX_MESSAGE) {
          shown.push(`…and ${candidates.length - i} more`);
          break;
        }
        shown.push(row);
        used += row.length + 1;
      }
      content = `${intro}${shown.join('\n')}\n${ask}`;
    }
    try {
      const dm = await user.send({ content, allowedMentions: { parse: [] } });
      const mineEdits = this.edits.get(user.id) ?? new Map();
      mineEdits.set(dm.id, {
        channelId: fresh.channel.id,
        messageId: fresh.id,
        campaignId: c.id,
        manager,
        candidates,
        dmChannelId: dm.channel.id,
        expires: Date.now() + EDIT_MS,
      });
      this.edits.set(user.id, mineEdits);
    } catch {
      await this.#notice(message, user, 'I couldn\'t send you a private message. Allow direct messages from this server\'s members, then react 📝 again.');
    }
  }

  /** The edit is done: every 📝 on the line goes (everyone's; needs Manage Messages). */
  async #clearEditReactions(message) {
    const reaction = message.reactions?.cache.find((r) => r.emoji.name?.replace(/\uFE0F/g, '') === EDIT_EMOJI);
    if (!reaction) return;
    try {
      await reaction.remove();
    } catch (err) {
      if (err.code !== 50013) return log.warn('could not clear the 📝 reactions on an edited line:', err.message);
      // Missing Manage Messages: said once per channel, and the reactions stay.
      const where = message.channel.parentId ?? message.channel.id;
      if (this.warned.has(where)) return;
      this.warned.add(where);
      log.warn(
        `Cuckoo needs Manage Messages in #${message.channel.parent?.name ?? where} to clear 📝 reactions after an edit; ` +
          'give its role that permission there, or re-invite it with the link in the log.',
      );
    }
  }

  /** A private message to the bot: the reply to a 📝 (to the one it replies to, else the newest). */
  async onDirectMessage(dm) {
    const pending = this.edits.get(dm.author.id);
    if (!pending) return;
    const say = (content) => dm.reply({ content, allowedMentions: { parse: [] } }).catch(() => {});
    const forget = (id) => {
      pending.delete(id);
      if (!pending.size) this.edits.delete(dm.author.id);
    };
    const ref = dm.reference?.messageId;
    const id = ref && pending.has(ref) ? ref : [...pending.keys()].at(-1);
    const edit = pending.get(id);
    if (dm.channel.id !== edit.dmChannelId) return;
    if (Date.now() > edit.expires) {
      for (const [k, e] of pending) if (Date.now() > e.expires) forget(k);
      return say('That edit timed out. React 📝 to the line again.');
    }
    let text = dm.content.trim();
    if (!text) return;
    if (/^cancel$/i.test(text)) {
      forget(id);
      return say('Left as it was.');
    }
    let pick = edit.candidates[0];
    if (edit.candidates.length > 1) {
      const m = text.match(/^(\d+)\s*[:.)-]\s*([\s\S]+)$/);
      pick = m ? edit.candidates[Number(m[1]) - 1] : null;
      if (!pick) return say(`Start with the line's number, 1 to ${edit.candidates.length}, then a colon: \`2: …\`.`);
      text = m[2].trim();
    }
    text = text.replace(/\s*\n\s*/g, ' '); // one line stays one line
    const c = this.db.campaign(edit.campaignId);
    if (!c) {
      forget(id);
      return say('That campaign no longer exists.');
    }
    const channel = await this.client.channels.fetch(edit.channelId).catch(() => null);
    if (!channel) {
      forget(id);
      return say('That line no longer exists.');
    }
    // Still allowed? (Removed from the campaign since, say.)
    const member = await channel.guild.members.fetch(dm.author.id).catch(() => null);
    const listed = member && (canManage(member, c, this.db) || c.dms.includes(member.id) || c.players.some((p) => p.userId === member.id));
    if (!listed || (edit.manager && !canManage(member, c, this.db))) {
      forget(id);
      return say('You can no longer edit that line.');
    }
    const result = await changeMessage(channel, edit.messageId, async (message) => {
      if (!message) return { gone: true };
      const lines = message.content.split('\n');
      const at = lines[pick.index] === pick.line ? pick.index : lines.indexOf(pick.line);
      if (at < 0) return { changed: true };
      lines[at] = `${pick.prefix}${md(text)}`;
      const content = lines.join('\n');
      if (content.length > MAX_MESSAGE) return { over: content.length - MAX_MESSAGE };
      try {
        await reopen(message);
        await message.edit({ content, allowedMentions: { parse: [] } });
      } catch (err) {
        return { failed: err.message };
      }
      await this.#clearEditReactions(message);
      return { url: message.url };
    });
    if (result.gone) {
      forget(id);
      return say('That line no longer exists.');
    }
    if (result.changed) {
      forget(id);
      return say('That line has changed since. React 📝 to it again.');
    }
    if (result.over) return say(`That's too long by ${result.over} characters. Send a shorter one.`);
    if (result.failed) return say(`I couldn't edit that line (${result.failed}). Try again.`);
    forget(id);
    if (pick.utteranceId != null) {
      const reply = await this.#ask({ type: 'edit_line', utterance_id: pick.utteranceId, campaign_id: c.id, text });
      if (!reply) log.warn(`[lines] an edited line in "${c.name}" keeps its old text in the learning data (transcriber unavailable)`);
    }
    // Capitalized words the correction put in are names Whisper got wrong: it gets them in its prompt from now on.
    const learned = correctedNames(pick.raw, text);
    if (learned.length && this.db.learnWords(c.id, learned)) this.sync?.(c.id);
    log.info(`[lines] ${dm.author.username} edited a line in "${c.name}"`);
    return say(`Edited: ${result.url}`);
  }
}
