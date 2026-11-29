// Naming the voice of a transcript line, from Discord: a line's message menu
// (Apps → "Name this voice") or a 🏷️ reaction on it. Both offer the speaker's
// names (a player's character and personas; the NPCs for a DM's line). The
// worker keeps the name on the line and gives it to the learned voice the line
// belongs to, so every similar line goes by it.
//
// Custom ids: "cl:<pick|typed>:<m|r>:<message id>:<user id>", m = from the
// message menu (a private reply), r = from a reaction (a public prompt in the
// thread, for that user only, deleted once used).
import {
  ActionRowBuilder,
  ApplicationCommandType,
  ContextMenuCommandBuilder,
  LabelBuilder,
  MessageFlags,
  ModalBuilder,
  StringSelectMenuBuilder,
  TextInputBuilder,
  TextInputStyle,
  escapeMarkdown,
} from 'discord.js';
import { aliases, fullName } from './names.js';
import { canManage } from './permissions.js';
import { log } from './log.js';

export const NAME_EMOJI = '🏷️';
export const nameCommand = new ContextMenuCommandBuilder().setName('Name this voice').setType(ApplicationCommandType.Message);

const OTHER = '\u0001other'; // the "type a name" option; no name can be this
const PROMPT_MS = 5 * 60_000; // an unused reaction prompt is deleted after this
const NOTICE_MS = 20_000; // a refusal posted in reply to a reaction is deleted after this
const md = (s) => escapeMarkdown(String(s ?? ''));
const clip = (s, n) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);
const lower = (s) => s.toLocaleLowerCase('en-US');
const ephemeral = (content, extra = {}) => ({ content, flags: MessageFlags.Ephemeral, allowedMentions: { parse: [] }, ...extra });

// A transcript line: optional tags, then "**Who:**" or "*(Who)* **Voice:**", then the text (see session.js).
export const LINE = /^((?:🎭 |💬 )?(?:🗣️ )?)(?:\*\((.+?)\)\* \*\*(.+?):\*\*|\*\*(.+?):\*\*) /u;

/**
 * Reopens a message's thread if it's archived (transcript threads archive a
 * day after the session): Discord refuses edits and deletes there otherwise.
 */
export async function reopen(message) {
  const thread = message.channel;
  if (thread?.isThread() && thread.archived) {
    await thread.setArchived(false, 'Cuckoo: a transcript line is being changed').catch(() => {});
  }
}

const chains = new Map(); // message id -> the tail of its queue of changes

/**
 * Changes a transcript message one change at a time, each working on a fresh
 * copy fetched from Discord (null if it's gone), so a 📝 edit, a ❌ and a 🏷️
 * relabel landing together never undo each other. Returns what `fn` returns.
 */
export function changeMessage(channel, messageId, fn) {
  const run = (chains.get(messageId) ?? Promise.resolve()).then(async () =>
    fn(await channel.messages.fetch({ message: messageId, force: true }).catch(() => null)),
  );
  const tail = run.catch(() => {});
  chains.set(messageId, tail);
  tail.then(() => {
    if (chains.get(messageId) === tail) chains.delete(messageId);
  });
  return run;
}

/** Someone refused or something missing: the message is shown to them. */
class Refusal extends Error {}

export class LineNamer {
  constructor({ client, db, transcriber, displayName }) {
    this.client = client;
    this.db = db;
    this.transcriber = transcriber;
    this.displayName = displayName; // (guild, userId) => Promise<name>
    this.prompts = new Map(); // `${messageId}:${userId}` -> { message, timer }: open reaction prompts
  }

  // -------------------------------------------------------------------------
  // Entry points

  /** Apps → "Name this voice" on a message. */
  async fromCommand(interaction) {
    await interaction.deferReply({ flags: MessageFlags.Ephemeral });
    try {
      const line = await this.#prepare(interaction.member, interaction.targetMessage);
      await interaction.editReply({ ...(await this.#prompt(line, 'm', interaction.user.id)), allowedMentions: { parse: [] } });
    } catch (err) {
      if (!(err instanceof Refusal)) throw err;
      await interaction.editReply({ content: err.message, allowedMentions: { parse: [] } });
    }
  }

  /** A 🏷️ reaction on one of the bot's messages. */
  async fromReaction(message, user) {
    const key = `${message.id}:${user.id}`;
    if (this.prompts.has(key)) return; // already asked, or being asked
    this.prompts.set(key, null); // held while the prompt is worked out, so a second 🏷️ doesn't post another
    const mention = { users: [user.id], repliedUser: false };
    try {
      const member = await message.guild?.members.fetch(user.id).catch(() => null);
      if (!member) {
        this.prompts.delete(key);
        return;
      }
      const line = await this.#prepare(member, message);
      const prompt = await message.reply({ ...(await this.#prompt(line, 'r', user.id)), allowedMentions: mention });
      const timer = setTimeout(() => this.#closePrompt(key), PROMPT_MS);
      timer.unref?.();
      this.prompts.set(key, { message: prompt, timer });
    } catch (err) {
      this.prompts.delete(key);
      if (!(err instanceof Refusal)) throw err;
      // Not a transcript line at all: say nothing.
      if (err.quiet) return;
      const notice = await message.reply({ content: `<@${user.id}> ${err.message}`, allowedMentions: mention }).catch(() => null);
      if (notice) setTimeout(() => notice.delete().catch(() => {}), NOTICE_MS).unref?.();
    }
  }

  /** The name picker's dropdown and form. */
  async handle(interaction) {
    const [, action, mode, messageId, userId] = interaction.customId.split(':');
    if (interaction.user.id !== userId) {
      return interaction.reply(ephemeral(`This menu is for <@${userId}>. Use 🏷️ or the line's Apps menu to name a line yourself.`));
    }
    const typed = action === 'typed';
    if (!typed && interaction.values[0] === OTHER) {
      return interaction.showModal(
        new ModalBuilder()
          .setCustomId(`cl:typed:${mode}:${messageId}:${userId}`)
          .setTitle('Name this voice')
          .addLabelComponents(
            new LabelBuilder()
              .setLabel('Name')
              .setDescription('One of the speaker\'s names: their character, a persona, or for a DM an NPC')
              .setTextInputComponent(new TextInputBuilder().setCustomId('name').setStyle(TextInputStyle.Short).setMaxLength(100).setRequired(true)),
          ),
      );
    }
    // Answer at once: the transcriber may be busy with a live session. From the
    // message menu the private reply is updated; under a public prompt the
    // answer is private and the prompt goes.
    if (mode === 'm') await interaction.deferUpdate();
    else await interaction.deferReply({ flags: MessageFlags.Ephemeral });
    let text;
    try {
      const message = await interaction.channel.messages.fetch(messageId).catch(() => null);
      if (!message) throw new Refusal('That line no longer exists.');
      const line = await this.#prepare(interaction.member, message);
      const wanted = typed ? interaction.fields.getTextInputValue('name') : interaction.values[0];
      const name = this.#resolve(line, wanted);
      if (!name) throw new Refusal(`"${md(wanted.trim())}" isn't one of ${line.whose} names.${line.add}`);
      text = await this.#name(line, name);
    } catch (err) {
      if (!(err instanceof Refusal)) throw err;
      text = `⚠ ${err.message}`;
    }
    await interaction.editReply({ content: text, components: [], allowedMentions: { parse: [] } });
    if (mode === 'r' && !text.startsWith('⚠')) {
      const key = `${messageId}:${userId}`;
      const tracked = this.prompts.get(key);
      this.#closePrompt(key);
      if (!tracked) interaction.message?.delete().catch(() => {}); // a prompt from before a restart
    }
  }

  // -------------------------------------------------------------------------

  #closePrompt(key) {
    const open = this.prompts.get(key);
    if (!open) return; // none, or still being posted
    clearTimeout(open.timer);
    this.prompts.delete(key);
    open.message.delete().catch(() => {});
  }

  async #ask(fields) {
    if (!this.transcriber.open) throw new Refusal('The transcriber is still starting up; try again in a minute.');
    let timer;
    try {
      return await Promise.race([
        this.transcriber.request(fields),
        new Promise((_, reject) => {
          timer = setTimeout(() => reject(new Refusal('The transcriber is busy and didn\'t answer; try again later.')), 30_000);
        }),
      ]);
    } finally {
      clearTimeout(timer);
    }
  }

  /**
   * Checks that `message` is a stored transcript line `member` may name, and
   * works out whose it is and which names they can pick. Throws a Refusal.
   */
  async #prepare(member, message) {
    const quiet = (msg) => Object.assign(new Refusal(msg), { quiet: true });
    const thread = message.channel;
    const c = thread?.isThread() ? this.db.campaignByScribe(thread.parentId) : null;
    if (message.author?.id !== this.client.user.id || !c || c.guildId !== message.guildId || c.scribeChannelId !== thread.parentId) {
      throw quiet('Only lines in a campaign\'s transcript threads can be named.');
    }
    const info = await this.#ask({ type: 'line', message_id: message.id });
    if (info.learning === false) throw new Refusal('Learning is turned off (`[learning] enabled`), so voices can\'t be named.');
    const why = {
      unknown: 'That message isn\'t a kept transcript line (guests\' lines and Cuckoo\'s notes aren\'t kept).',
      several: 'That message holds several lines, packed together during a burst. Name a line that\'s posted on its own.',
      short: 'That line is too short (under 1.5 s) for Cuckoo to tell the voice.',
    }[info.status];
    if (why) throw (info.status === 'unknown' ? quiet(why) : new Refusal(why));
    if (info.campaign_id !== c.id) throw quiet('That line is from another campaign that used this channel before; it can\'t be named here.');

    const speaker = info.user_id;
    const dm = c.dms.includes(speaker);
    const player = c.players.find((p) => p.userId === speaker);
    if (!dm && !player) throw new Refusal('That speaker is no longer one of this campaign\'s DMs or players.');
    if (member.id !== speaker && !canManage(member, c, this.db)) {
      throw new Refusal('Only the speaker, the campaign\'s DMs or an admin can name this line.');
    }
    // Each entry: [aliases, the name it goes by].
    const entries = dm
      ? c.npcs.map((n) => [aliases(n), fullName(n)])
      : [
          ...(player.character ? [[[player.character], player.character]] : []),
          ...c.personas.filter((x) => x.ownerId === speaker).map((x) => [aliases(x.name), fullName(x.name)]),
        ];
    const self = member.id === speaker;
    const whose = self ? 'your' : `${md(await this.displayName(message.guild, speaker))}'s`;
    const add = dm
      ? ' Add NPC names in `/cuckoo setup` → the campaign → Change… → Names.'
      : self
        ? ' Add them with **My character** and **My personas** in `/cuckoo setup`.'
        : ' Add them in `/cuckoo setup` → the campaign → Change… → Names.';
    if (!entries.length) throw new Refusal(`There are no ${dm ? 'NPC names' : `${self ? 'names of yours' : 'names for this player'}`} to pick from yet.${add}`);
    return { c, message, speaker, dm, player, entries, whose, add, current: info.name, by: member.user?.username ?? member.id };
  }

  /** `wanted` as one of the line's names (any alias, any case), or null. */
  #resolve(line, wanted) {
    const w = lower(String(wanted ?? '').trim());
    return line.entries.find(([names]) => names.some((n) => lower(n) === w))?.[1] ?? null;
  }

  async #prompt(line, mode, userId) {
    const names = [...new Set(line.entries.map(([, name]) => name))].sort((a, b) => a.localeCompare(b));
    const options = (names.length > 25 ? names.slice(0, 24) : names).map((n) => ({ label: clip(n, 100), value: n, default: n === line.current }));
    if (names.length > 25) options.push({ label: 'Other: type a name…', value: OTHER });
    const excerpt = clip(line.message.content.replace(/\s+/g, ' '), 200);
    return {
      content:
        `${mode === 'r' ? `<@${userId}>, w` : 'W'}hose voice is this line?\n> ${excerpt}\n` +
        `-# Cuckoo gives the name to every line in the same voice.${line.current ? ` Named so far: ${md(line.current)}.` : ''}`,
      components: [
        new ActionRowBuilder().addComponents(
          new StringSelectMenuBuilder().setCustomId(`cl:pick:${mode}:${line.message.id}:${userId}`).setPlaceholder('Pick a name').addOptions(options),
        ),
      ],
    };
  }

  /** Names the line's voice and relabels the line itself; returns what to tell the person. */
  async #name(line, name) {
    const reply = await this.#ask({ type: 'name_line', message_id: line.message.id, campaign_id: line.c.id, name });
    if (reply.learning === false) throw new Refusal('Learning is turned off (`[learning] enabled`), so voices can\'t be named.');
    if (reply.status !== 'ok') throw new Refusal('That line can\'t be named any more.');
    const own = line.player?.character && lower(line.player.character) === lower(name);
    await this.#relabel(line.message, own ? null : name);
    log.info(`[voice] ${line.by} named a line in "${line.c.name}"${reply.voice ? ', and its learned voice with it' : ''}`);
    if (own) return `Noted: that line is ${md(name)}, the character's own voice.`;
    if (!reply.voice) return `Named **${md(name)}**. Cuckoo hasn't learned this voice yet; once it recurs enough, its lines show as ${md(name)}.`;
    const known = `Named **${md(name)}**. Cuckoo already knows this voice${reply.lines ? ` (${reply.lines} lines)` : ''}`;
    return reply.tagging
      ? `${known}: its lines show as ${md(name)} from now on.`
      : `${known}; its lines show as ${md(name)} once Cuckoo is sure enough to tag it.`;
  }

  /** Rewrites the line's label: "*(Who)* **Name:**", or plain "**Who:**" for a character's own voice. */
  #relabel(message, name) {
    return changeMessage(message.channel, message.id, async (fresh) => {
      const m = fresh?.content.match(LINE);
      if (!m) return;
      const who = m[2] ?? m[4];
      const label = name ? `*(${who})* **${md(name)}:**` : `**${who}:**`;
      const content = `${m[1]}${label} ${fresh.content.slice(m[0].length)}`;
      if (content === fresh.content || content.length > 2000) return;
      await reopen(fresh);
      await fresh.edit({ content, allowedMentions: { parse: [] } }).catch((err) => log.warn('could not relabel a named line:', err.message));
    });
  }
}
