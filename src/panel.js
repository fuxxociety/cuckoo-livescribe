// The /cuckoo setup panel: one private message that every click updates in
// place. Dropdowns only move between screens; buttons open the pop-up forms
// (a dropdown that opens a form can't be picked again after the form is
// cancelled). Every handler works out the caller's role afresh (permissions.js);
// a custom id only says which campaign or person it's about.
//
// Custom ids: "ck:<action>[:<campaign id>[:<user or voice id>]]".
import {
  ActionRowBuilder,
  ButtonBuilder,
  ButtonStyle,
  ChannelSelectMenuBuilder,
  ChannelType,
  EmbedBuilder,
  LabelBuilder,
  MessageFlags,
  ModalBuilder,
  PermissionFlagsBits,
  StringSelectMenuBuilder,
  TextInputBuilder,
  TextInputStyle,
  UserSelectMenuBuilder,
  escapeMarkdown,
} from 'discord.js';
import { cleanName, LIMITS, SettingsError } from './db.js';
import {
  CALLER_SCRIBE_NEEDS,
  CALLER_VOICE_NEEDS,
  SCRIBE_NEEDS,
  VOICE_NEEDS,
  canManage,
  inviteUrl,
  isAdmin,
  missing,
  roleIn,
} from './permissions.js';
import {
  describeSlot,
  discordTime,
  findConflict,
  nextOccurrence,
  slotsFromForm,
  WEEKDAY_NAMES,
  zoneChoices,
} from './schedule.js';
import { aliases, promptNames, scribeChannelName } from './names.js';
import { log } from './log.js';

const COLOR = 0x5b7c99;
const OTHER_ZONE = 'other';
const md = (s) => escapeMarkdown(String(s ?? ''));
const clip = (s, n) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);

/** Joins lines up to `max` characters, ending with "…and N more" if some didn't fit. */
function fitLines(lines, max = 1024) {
  const out = [];
  let used = 0;
  for (let i = 0; i < lines.length; i++) {
    const more = `…and ${lines.length - i} more`;
    if (used + lines[i].length + 1 > max - (i < lines.length - 1 ? more.length + 1 : 0)) {
      out.push(more);
      break;
    }
    out.push(lines[i]);
    used += lines[i].length + 1;
  }
  return out.join('\n') || '—';
}

const row = (...components) => new ActionRowBuilder().addComponents(...components);
const button = (id, label, style = ButtonStyle.Secondary, disabled = false) =>
  new ButtonBuilder().setCustomId(id).setLabel(label).setStyle(style).setDisabled(disabled);
const back = (id) => button(id, 'Back');

export class Panel {
  constructor({ client, db, config, transcriber, scheduler, syncCampaign }) {
    this.client = client;
    this.db = db;
    this.config = config;
    this.transcriber = transcriber;
    this.scheduler = scheduler;
    this.sync = syncCampaign;
    this.names = new Map(); // `${guildId}:${userId}` -> display name
    this.lookups = new Map(); // `${guildId}:${userId}` -> Promise<name>, while being fetched
    this.creating = new Set(); // campaign ids with a scribe channel being created
  }

  // -------------------------------------------------------------------------
  // Entry points

  async open(interaction) {
    await interaction.deferReply({ flags: MessageFlags.Ephemeral });
    await interaction.editReply({ ...(await this.#home(interaction)), allowedMentions: { parse: [] } });
  }

  async handle(interaction) {
    const [, action, a, b, c] = interaction.customId.split(':');
    const member = interaction.member;
    const campaign = a && /^\d+$/.test(a) ? this.db.campaign(Number(a)) : null;
    if (a && /^\d+$/.test(a) && (!campaign || campaign.guildId !== interaction.guildId)) {
      return this.#show(interaction, await this.#home(interaction, 'That campaign no longer exists.'));
    }
    try {
      const handler = this.handlers[action];
      if (!handler) throw new Error(`unknown panel action ${action}`);
      return await handler.call(this, interaction, { member, campaign, b, c });
    } catch (err) {
      if (!(err instanceof SettingsError)) throw err;
      const msg = { content: `⚠ ${err.message}`, flags: MessageFlags.Ephemeral, allowedMentions: { parse: [] } };
      if (interaction.deferred || interaction.replied) await interaction.followUp(msg);
      else await interaction.reply(msg);
    }
  }

  /** Updates the panel message in place (or the reply, after a deferUpdate). */
  async #show(interaction, payload) {
    const p = { content: '', allowedMentions: { parse: [] }, ...payload };
    if (interaction.deferred || interaction.replied) return interaction.editReply(p);
    if (interaction.isMessageComponent() || (interaction.isModalSubmit() && interaction.isFromMessage())) {
      return interaction.update(p);
    }
    return interaction.reply({ ...p, flags: MessageFlags.Ephemeral });
  }

  #deny(interaction, what = 'do that') {
    return interaction.reply({ content: `You can't ${what} here.`, flags: MessageFlags.Ephemeral });
  }

  /** A person's display name on the server (cached), for embeds where mentions may not resolve. */
  async displayName(guild, userId) {
    const key = `${guild.id}:${userId}`;
    if (this.names.has(key)) return this.names.get(key);
    const fallback = `User …${userId.slice(-4)}`;
    // Already being looked up (it ran past #prefetch's budget): don't wait for it again.
    if (this.lookups.has(key)) return fallback;
    const cached = guild.members.cache?.get(userId);
    const lookup = (cached ? Promise.resolve(cached) : guild.members.fetch(userId))
      .then((m) => m.displayName)
      .catch(() => fallback)
      .then((name) => {
        this.lookups.delete(key);
        this.names.set(key, name);
        setTimeout(() => this.names.delete(key), 10 * 60_000).unref?.();
        return name;
      });
    this.lookups.set(key, lookup);
    return lookup;
  }

  /**
   * Looks up the display names a screen needs, all at once and for at most
   * 1.5 s, so the panel answers within Discord's 3 seconds even when the
   * members aren't cached. Anyone not found in time shows as "User …1234".
   */
  async #prefetch(guild, ids) {
    const todo = [...new Set(ids.filter(Boolean))].filter((id) => !this.names.has(`${guild.id}:${id}`));
    if (!todo.length) return;
    await Promise.race([
      Promise.all(todo.map((id) => this.displayName(guild, id))),
      new Promise((r) => setTimeout(r, 1500)),
    ]);
  }

  #people(c) {
    return [...c.dms, ...c.players.map((p) => p.userId)];
  }

  /** A worker request for the panel: refused at once while the worker is starting, and given up on after 30 s. */
  async #ask(fields) {
    if (!this.transcriber.open) throw new SettingsError('The transcriber is still starting up; try again in a minute.');
    let timer;
    try {
      return await Promise.race([
        this.transcriber.request(fields),
        new Promise((_, reject) => {
          timer = setTimeout(() => reject(new SettingsError('The transcriber is busy and didn\'t answer; try again later.')), 30_000);
        }),
      ]);
    } finally {
      clearTimeout(timer);
    }
  }

  async #person(guild, userId) {
    return userId ? `${md(await this.displayName(guild, userId))} (<@${userId}>)` : '—';
  }

  async #personList(guild, ids, max = 1024) {
    return ids.length ? fitLines(await Promise.all(ids.map((id) => this.#person(guild, id))), max) : '—';
  }

  // -------------------------------------------------------------------------
  // Screens

  async #home(interaction, note = '') {
    const guild = interaction.guild;
    const member = interaction.member;
    const admin = isAdmin(member, this.db);
    const campaigns = this.db.campaigns(guild.id);
    const now = Date.now();
    await this.#prefetch(guild, campaigns.flatMap((c) => c.dms));
    const embed = new EmbedBuilder().setColor(COLOR).setTitle(`Cuckoo on ${clip(guild.name, 200)}`);
    const lines = [];
    for (const c of campaigns.slice(0, 25)) {
      const next = nextOccurrence(c.slots, now);
      lines.push(
        `**${md(c.name)}**: ${c.voiceChannelId ? `<#${c.voiceChannelId}>` : '⚠ no voice channel'} → ` +
          `${c.scribeChannelId ? `<#${c.scribeChannelId}>` : c.pending ? '⚠ waiting for ✅' : '⚠ no scribe channel'}; ` +
          `${c.dms.length > 1 ? 'DMs' : 'DM'} ${c.dms.length ? md((await Promise.all(c.dms.map((id) => this.displayName(guild, id)))).join(', ')) : '—'}; ` +
          `next ${next ? discordTime(next.start, 'f') : 'not scheduled'}`,
      );
    }
    embed.setDescription(
      (note ? `${note}\n\n` : '') +
        (lines.length ? fitLines(lines, 3800) : admin ? 'No campaigns yet. Create one with **New campaign**.' : 'No campaigns yet.'),
    );
    const components = [];
    if (campaigns.length) {
      components.push(
        row(
          new StringSelectMenuBuilder()
            .setCustomId('ck:open')
            .setPlaceholder('Open campaign')
            .addOptions(campaigns.slice(0, 25).map((c) => ({ label: clip(c.name, 100), value: String(c.id) }))),
        ),
      );
    }
    const buttons = [];
    if (admin) {
      buttons.push(button('ck:new', 'New campaign', ButtonStyle.Primary, campaigns.length >= LIMITS.perDropdown));
      buttons.push(button('ck:admins', 'Admins'));
    }
    buttons.push(button('ck:close', 'Close'));
    components.push(row(...buttons));
    return { embeds: [embed], components };
  }

  /** The campaign summary, limited to what the caller may see (§4). */
  async #summary(guild, member, c, note = '') {
    const role = roleIn(member, c, this.db);
    const all = role === 'admin' || role === 'dm';
    const me = guild.members.me;
    await this.#prefetch(guild, this.#people(c));
    const now = Date.now();
    const embed = new EmbedBuilder().setColor(COLOR).setTitle(clip(c.name, 250));
    const warn = [];
    const voice = c.voiceChannelId ? guild.channels.cache.get(c.voiceChannelId) : null;
    const scribe = c.scribeChannelId ? guild.channels.cache.get(c.scribeChannelId) : null;
    if (!c.voiceChannelId) warn.push('⚠ no voice channel');
    else if (voice && missing(voice, me, VOICE_NEEDS).length) warn.push(`⚠ Cuckoo lacks ${missing(voice, me, VOICE_NEEDS).join(', ')} in <#${voice.id}>`);
    if (c.pending) warn.push(`⚠ waiting for ✅ in <#${c.pending.channelId}>`);
    else if (!c.scribeChannelId) warn.push('⚠ no scribe channel');
    else if (scribe && missing(scribe, me, SCRIBE_NEEDS).length) warn.push(`⚠ Cuckoo lacks ${missing(scribe, me, SCRIBE_NEEDS).join(', ')} in <#${scribe.id}>`);
    const next = nextOccurrence(c.slots, now);
    embed.setDescription(
      [note, ...warn].filter(Boolean).join('\n') ||
        (next ? `Next session ${discordTime(next.start, 'F')}` : 'No session times yet.'),
    );
    if (note || warn.length) embed.addFields({ name: 'Next session', value: next ? discordTime(next.start, 'F') : 'not scheduled', inline: false });
    embed.addFields(
      { name: 'Voice channel', value: c.voiceChannelId ? `<#${c.voiceChannelId}>` : '—', inline: true },
      { name: 'Scribe channel', value: c.scribeChannelId ? `<#${c.scribeChannelId}>` : '—', inline: true },
      { name: 'Min people', value: String(c.minPeople), inline: true },
      { name: c.dms.length > 1 ? `DMs (${c.dms.length})` : 'DM', value: await this.#personList(guild, c.dms, 400), inline: false },
    );
    const players = [];
    for (const p of c.players) {
      players.push(`${await this.#person(guild, p.userId)}: ${p.character ? `**${md(p.character)}**` : '*no character yet*'}`);
    }
    embed.addFields({ name: `Players (${c.players.length})`, value: fitLines(players) });
    embed.addFields({
      name: 'Session times',
      value: fitLines(c.slots.map((s) => describeSlot(s, this.config.timezone, now))),
    });
    const mine = c.personas.filter((p) => p.ownerId === member.id).map((p) => md(p.name));
    if (all) {
      const personas = [];
      for (const p of c.players) {
        const names = c.personas.filter((x) => x.ownerId === p.userId).map((x) => md(x.name));
        if (names.length) personas.push(`${md(p.character || (await this.displayName(guild, p.userId)))}: ${names.join(', ')}`);
      }
      embed.addFields(
        { name: 'Personas', value: fitLines(personas) },
        { name: 'NPCs', value: clip(c.npcs.map(md).join(', ') || '—', 1024) },
        { name: 'Prompt', value: clip(md(c.prompt) || '—', 1024) },
      );
    } else if (role === 'player') {
      embed.addFields({ name: 'Your personas', value: clip(mine.join(', ') || '—', 1024) });
    }
    return { embed, role };
  }

  async #campaignScreen(interaction, c, note = '') {
    const { embed, role } = await this.#summary(interaction.guild, interaction.member, c, note);
    const components = [];
    if (role === 'admin' || role === 'dm') {
      const sections = ['General', 'Channels', 'People', 'Schedule', 'Names', 'Voices'];
      if (role === 'admin') sections.push('Delete');
      components.push(
        row(
          new StringSelectMenuBuilder()
            .setCustomId(`ck:section:${c.id}`)
            .setPlaceholder('Change…')
            .addOptions(sections.map((s) => ({ label: s, value: s.toLowerCase() }))),
        ),
      );
    }
    const buttons = [];
    if (c.players.some((p) => p.userId === interaction.member.id)) {
      buttons.push(
        button(`ck:mychar:${c.id}`, 'My character', ButtonStyle.Primary),
        button(`ck:mypersonas:${c.id}`, 'My personas'),
      );
    }
    buttons.push(back('ck:home'));
    components.push(row(...buttons));
    return { embeds: [embed], components };
  }

  #screen(title, description, components) {
    return {
      embeds: [new EmbedBuilder().setColor(COLOR).setTitle(clip(title, 250)).setDescription(clip(description || '—', 4000))],
      components,
    };
  }

  async #section(interaction, c, section, note = '', { zone = null } = {}) {
    const guild = interaction.guild;
    const now = Date.now();
    const backRow = (...extra) => row(...extra, back(`ck:campaign:${c.id}`));
    await this.#prefetch(guild, this.#people(c));
    switch (section) {
      case 'general':
        return this.#screen(
          `${c.name}: general`,
          `${note ? `${note}\n\n` : ''}**Name:** ${md(c.name)}\n**Min people:** ${c.minPeople} of its DMs and players in voice before Cuckoo joins\n` +
            `**Prompt:** ${md(c.prompt) || '—'}\n\n-# The prompt is extra vocabulary for Whisper, up to ${LIMITS.prompt} characters. Names come from characters, personas and NPCs on their own.`,
          [backRow(button(`ck:editgeneral:${c.id}`, 'Edit', ButtonStyle.Primary))],
        );
      case 'channels': {
        const voice = new ChannelSelectMenuBuilder()
          .setCustomId(`ck:voice:${c.id}`)
          .setPlaceholder('Voice channel')
          .setChannelTypes(ChannelType.GuildVoice, ChannelType.GuildStageVoice);
        if (c.voiceChannelId) voice.setDefaultChannels(c.voiceChannelId);
        const scribe = new ChannelSelectMenuBuilder()
          .setCustomId(`ck:scribe:${c.id}`)
          .setPlaceholder('Scribe channel (transcripts)')
          .setChannelTypes(ChannelType.GuildText);
        const current = c.pending?.channelId ?? c.scribeChannelId;
        if (current) scribe.setDefaultChannels(current);
        const canCreate = !c.scribeChannelId && !c.pending;
        return this.#screen(
          `${c.name}: channels`,
          `${note ? `${note}\n\n` : ''}**Voice:** ${c.voiceChannelId ? `<#${c.voiceChannelId}>` : '—'} (campaigns may share one)\n` +
            `**Scribe:** ${c.scribeChannelId ? `<#${c.scribeChannelId}>` : '—'}${c.pending ? `, ⚠ waiting for <@${c.pending.by}>'s ✅ in <#${c.pending.channelId}>` : ''} (one per campaign)\n\n` +
            '-# A new scribe channel only starts receiving transcripts once whoever picked it reacts ✅ to Cuckoo\'s message there.',
          [row(voice), row(scribe), backRow(button(`ck:mkscribe:${c.id}`, 'Create scribe channel', ButtonStyle.Primary, !canCreate))],
        );
      }
      case 'people': {
        const players = [];
        for (const p of c.players) {
          players.push(`${await this.#person(guild, p.userId)}: ${p.character ? `**${md(p.character)}**` : '*no character yet*'}`);
        }
        const components = [];
        if (c.players.length) {
          const opts = [];
          for (const p of c.players) {
            opts.push({
              label: clip(`${await this.displayName(guild, p.userId)}${p.character ? `: ${p.character}` : ''}`, 100),
              value: p.userId,
            });
          }
          components.push(row(new StringSelectMenuBuilder().setCustomId(`ck:charfor:${c.id}`).setPlaceholder('Set character for…').addOptions(opts)));
        }
        components.push(backRow(button(`ck:peopleedit:${c.id}`, 'Edit DMs and players', ButtonStyle.Primary)));
        return this.#screen(
          `${c.name}: people`,
          `${note ? `${note}\n\n` : ''}**DM(s):**\n${await this.#personList(guild, c.dms)}\n` +
            `**Players:**\n${players.length ? fitLines(players, 2500) : '—'}\n\n` +
            'Everyone else in voice is a guest: transcribed under their Discord name, with nothing stored.\n' +
            '-# Removing a player keeps their learned voice, and sets their character and personas aside until they return as that character.',
          components,
        );
      }
      case 'schedule': {
        const choices = zoneChoices(this.config.timezone);
        const picked = zone === OTHER_ZONE || choices.some((z) => z.tz === zone) ? zone : choices[0].tz;
        const components = [
          row(
            new StringSelectMenuBuilder()
              .setCustomId(`ck:slotzone:${c.id}`)
              .setPlaceholder('Time zone of a new slot')
              .addOptions([
                ...choices.map((z) => ({ label: clip(z.label, 100), value: z.tz, default: z.tz === picked })),
                { label: 'Other: type it in the form', value: OTHER_ZONE, default: picked === OTHER_ZONE },
              ]),
          ),
        ];
        if (c.slots.length) {
          components.push(
            row(
              new StringSelectMenuBuilder()
                .setCustomId(`ck:rmslot:${c.id}`)
                .setPlaceholder('Remove a slot')
                .addOptions(c.slots.map((s) => ({ label: clip(describeSlot(s, this.config.timezone, now, { short: true }), 100), value: String(s.id) }))),
            ),
          );
        }
        components.push(backRow(button(`ck:addslot:${c.id}:${picked}`, 'Add slot', ButtonStyle.Primary, c.slots.length >= LIMITS.perDropdown)));
        return this.#screen(
          `${c.name}: session times`,
          `${note ? `${note}\n\n` : ''}${c.slots.map((s) => `- ${describeSlot(s, this.config.timezone, now)}`).join('\n') || 'No slots yet.'}\n\n` +
            `-# Pick the time zone, then **Add slot**. Cuckoo joins from 5 minutes before a slot once ${c.minPeople} of its people are in voice. Times show in ${this.config.timezone}.`,
          components,
        );
      }
      case 'names': {
        const { dropped } = promptNames(c);
        const components = [];
        if (c.players.length) {
          const opts = [];
          for (const p of c.players) {
            opts.push({ label: clip(`${await this.displayName(guild, p.userId)}${p.character ? `: ${p.character}` : ''}`, 100), value: p.userId });
          }
          components.push(row(new StringSelectMenuBuilder().setCustomId(`ck:personasfor:${c.id}`).setPlaceholder('Edit personas of…').addOptions(opts)));
        }
        components.push(backRow(button(`ck:npcs:${c.id}`, 'Edit NPC names', ButtonStyle.Primary)));
        return this.#screen(
          `${c.name}: names`,
          `${note ? `${note}\n\n` : ''}**NPCs:** ${md(c.npcs.join(', ')) || '—'}\n` +
            (dropped.length ? `\n⚠ Too many names for Whisper's prompt; left out of it (still used for naming voices): ${md(dropped.join(', '))}\n` : '') +
            '\n-# NPCs are named by the DMs. Players name what they control (companions, pets, items) as their personas. ' +
              'Give one several names with "/": `Percival/Percy`. Any of them is recognized; transcripts use the longest.',
          components,
        );
      }
      case 'voices': {
        // A user picker: the DM plus 25 players would be one too many for a dropdown.
        const components = this.#people(c).length
          ? [row(new UserSelectMenuBuilder().setCustomId(`ck:voicesof:${c.id}`).setPlaceholder('Whose voices?').setMaxValues(1)), backRow()]
          : [backRow()];
        return this.#screen(
          `${c.name}: voices`,
          `${note ? `${note}\n\n` : ''}Pick a DM or a player to see the recurring voices Cuckoo has found for them in this campaign.`,
          components,
        );
      }
      case 'delete':
        return this.#screen(
          `Delete ${c.name}?`,
          'This deletes the campaign\'s settings and everything Cuckoo learned in it. The scribe channel and its threads stay.',
          [backRow(button(`ck:delyes:${c.id}`, 'Delete campaign', ButtonStyle.Danger))],
        );
      default:
        return this.#campaignScreen(interaction, c);
    }
  }

  async #voices(c, userId) {
    return (await this.#ask({ type: 'voices', campaign_id: c.id, user_id: userId })).voices ?? [];
  }

  /**
   * May the caller see and rename `uid`'s voices in `c`, and is `vid` (if
   * given) really one of them? The DM and admins: anyone listed in the
   * campaign. Players: only their own, while they're still a player.
   */
  async #voiceAccess(member, c, uid, vid = null) {
    const listed = this.#people(c).includes(uid);
    const self = member.id === uid && c.players.some((p) => p.userId === uid);
    if (!listed || (!canManage(member, c, this.db) && !self)) return null;
    if (vid === null) return {};
    const voice = (await this.#voices(c, uid)).find((v) => String(v.voice_id) === String(vid));
    return voice ? { voice } : null;
  }

  /** A person's voices in a campaign, with a dropdown to pick one to rename. */
  async #voicesScreen(interaction, c, userId, note = '') {
    const guild = interaction.guild;
    let voices = [];
    let problem = '';
    try {
      voices = await this.#voices(c, userId);
    } catch (err) {
      problem = err.message;
    }
    const own = interaction.member.id === userId && !canManage(interaction.member, c, this.db);
    const who = md(await this.displayName(guild, userId));
    const lines = voices.map(
      (v, i) => `${i + 1}. ${v.name ? `**${md(v.name)}**` : '*not named*'}${v.name_source === 'manual' ? ' (set by hand)' : v.name ? ' (learned)' : ''}: ${v.lines} lines in ${v.sessions} sessions`,
    );
    const components = [];
    if (voices.length) {
      components.push(
        row(
          new StringSelectMenuBuilder()
            .setCustomId(`ck:voicepick:${c.id}:${userId}`)
            .setPlaceholder('Rename a voice…')
            .addOptions(voices.slice(0, 25).map((v, i) => ({ label: clip(`${i + 1}. ${v.name ?? 'not named'}`, 100), value: String(v.voice_id) }))),
        ),
      );
    }
    components.push(row(back(own ? `ck:campaign:${c.id}` : `ck:section:${c.id}:voices`)));
    return this.#screen(
      `${own ? 'Your' : `${who}'s`} voices in ${c.name}`,
      `${note ? `${note}\n\n` : ''}${problem || (lines.length ? lines.join('\n') : 'No recurring voices yet. A put-on voice shows up here once it has recurred in several sessions.')}`,
      components,
    );
  }

  // -------------------------------------------------------------------------
  // Forms

  #modal(id, title, fields) {
    const m = new ModalBuilder().setCustomId(id).setTitle(clip(title, 45));
    for (const f of fields) {
      const label = new LabelBuilder().setLabel(clip(f.label, 45));
      if (f.description) label.setDescription(clip(f.description, 100));
      if (f.select) label.setStringSelectMenuComponent(f.select);
      else if (f.users) label.setUserSelectMenuComponent(f.users);
      else {
        const input = new TextInputBuilder()
          .setCustomId(f.id)
          .setStyle(f.long ? TextInputStyle.Paragraph : TextInputStyle.Short)
          .setRequired(f.required ?? false);
        if (f.max) input.setMaxLength(f.max);
        if (f.placeholder) input.setPlaceholder(clip(f.placeholder, 100));
        if (f.value) input.setValue(clip(f.value, f.max ?? 4000));
        label.setTextInputComponent(input);
      }
      m.addLabelComponents(label);
    }
    return m;
  }

  // -------------------------------------------------------------------------
  // Scribe channel confirmation

  /** Posts the ✅ request in a newly picked scribe channel and marks it pending. */
  async #requestScribe(interaction, c, channel) {
    const msg = await channel.send({
      content: `<@${interaction.user.id}> asked Cuckoo to post **${md(c.name)}** transcripts here. React ✅ to confirm.`,
      allowedMentions: { users: [interaction.user.id] },
    });
    try {
      // Checked again here: another campaign may have picked it meanwhile.
      this.db.setPendingScribe(c.id, { channelId: channel.id, messageId: msg.id, by: interaction.user.id });
    } catch (err) {
      await msg.delete().catch(() => {});
      throw err;
    }
    if (c.pending?.messageId) await this.#withdraw(c.pending);
    const reacted = await msg.react('✅').then(() => true, () => false);
    log.info(`scribe channel for "${c.name}" waiting for ✅`);
    return reacted;
  }

  /** Deletes a pending request's message. */
  async #withdraw(pending) {
    if (!pending?.messageId) return;
    const ch = await this.client.channels.fetch(pending.channelId).catch(() => null);
    await ch?.messages?.delete(pending.messageId).catch(() => {});
  }

  /**
   * A ✅ on one of the bot's messages: confirms a pending scribe channel if
   * it's the requester's, and they may still manage the campaign.
   */
  async confirmScribe(message, user) {
    const c = this.db.campaigns().find((x) => x.pending?.messageId === message.id);
    if (!c || c.pending.by !== user.id) return;
    const guild = this.client.guilds.cache.get(c.guildId);
    const member = await guild?.members.fetch(user.id).catch(() => null);
    if (!member || !canManage(member, c, this.db)) {
      log.info(`ignored a ✅ for "${c.name}": the requester can no longer manage it`);
      return;
    }
    this.db.confirmScribe(c.id);
    await message
      .edit({ content: `Confirmed by <@${user.id}>: **${md(c.name)}** transcripts go here.`, allowedMentions: { parse: [] } })
      .catch(() => {});
    log.info(`scribe channel for "${c.name}" confirmed`);
    this.sync(c.id);
  }

  // -------------------------------------------------------------------------
  // Handlers, by action

  handlers = {
    async home(interaction) {
      return this.#show(interaction, await this.#home(interaction));
    },
    async close(interaction) {
      return interaction.update({ content: 'Closed.', embeds: [], components: [] });
    },
    async open(interaction) {
      const c = this.db.campaign(Number(interaction.values[0]));
      if (!c || c.guildId !== interaction.guildId) return this.#show(interaction, await this.#home(interaction, 'That campaign no longer exists.'));
      return this.#show(interaction, await this.#campaignScreen(interaction, c));
    },
    async campaign(interaction, { campaign }) {
      return this.#show(interaction, await this.#campaignScreen(interaction, campaign));
    },

    // New campaign (admins)
    async new(interaction, { member }) {
      if (!isAdmin(member, this.db)) return this.#deny(interaction, 'create campaigns');
      return interaction.showModal(
        this.#modal('ck:newsave', 'New campaign', [
          { id: 'name', label: 'Name', max: LIMITS.campaignName, required: true },
          { id: 'min', label: 'Min people in voice before Cuckoo joins', max: 2, value: String(this.config.defaultMinPeople), required: true },
        ]),
      );
    },
    async newsave(interaction, { member }) {
      if (!isAdmin(member, this.db)) return this.#deny(interaction, 'create campaigns');
      const min = Number(interaction.fields.getTextInputValue('min'));
      if (!Number.isInteger(min) || min < 1 || min > 99) throw new SettingsError('Min people must be a whole number from 1 to 99.');
      const id = this.db.createCampaign({ guildId: interaction.guildId, name: interaction.fields.getTextInputValue('name'), minPeople: min });
      log.info(`campaign "${this.db.campaign(id).name}" created on ${interaction.guild.name}`);
      this.sync(id);
      return this.#show(interaction, await this.#campaignScreen(interaction, this.db.campaign(id), 'Created. Set its channels, people and session times below.'));
    },

    async section(interaction, { member, campaign, b }) {
      if (!canManage(member, campaign, this.db)) return this.#deny(interaction, 'change this campaign');
      const section = b ?? interaction.values?.[0];
      if (section === 'delete' && !isAdmin(member, this.db)) return this.#deny(interaction, 'delete campaigns');
      return this.#show(interaction, await this.#section(interaction, campaign, section));
    },

    // General
    async editgeneral(interaction, { member, campaign: c }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change this campaign');
      return interaction.showModal(
        this.#modal(`ck:generalsave:${c.id}`, `${c.name}: general`, [
          { id: 'name', label: 'Name', max: LIMITS.campaignName, value: c.name, required: true },
          { id: 'min', label: 'Min people in voice before Cuckoo joins', max: 2, value: String(c.minPeople), required: true },
          { id: 'prompt', label: 'Prompt: extra vocabulary for Whisper', long: true, max: LIMITS.prompt, value: c.prompt, placeholder: 'Places and terms Whisper misspells: Barovia, Vallaki, Amber Temple' },
        ]),
      );
    },
    async generalsave(interaction, { member, campaign: c }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change this campaign');
      this.db.updateGeneral(c.id, {
        name: interaction.fields.getTextInputValue('name'),
        minPeople: Number(interaction.fields.getTextInputValue('min')),
        prompt: interaction.fields.getTextInputValue('prompt'),
      });
      this.sync(c.id);
      return this.#show(interaction, await this.#section(interaction, this.db.campaign(c.id), 'general', 'Saved.'));
    },

    // Channels
    async voice(interaction, { member, campaign: c }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change this campaign');
      const channel = interaction.channels.first();
      if (!channel) {
        this.db.setVoiceChannel(c.id, null);
      } else {
        const mine = missing(channel, member, CALLER_VOICE_NEEDS);
        if (mine.length) throw new SettingsError(`You need ${mine.join(' and ')} in <#${channel.id}> to pick it.`);
        const bot = missing(channel, interaction.guild.members.me, VOICE_NEEDS);
        if (bot.length) throw new SettingsError(`Cuckoo needs ${bot.join(' and ')} in <#${channel.id}>. Give its role those permissions there first.`);
        this.db.setVoiceChannel(c.id, channel.id);
      }
      this.sync(c.id);
      return this.#show(interaction, await this.#section(interaction, this.db.campaign(c.id), 'channels', 'Saved.'));
    },
    async scribe(interaction, { member, campaign: c }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change this campaign');
      const channel = interaction.channels.first();
      if (!channel || channel.id === c.scribeChannelId) {
        // Back to the confirmed channel: withdraw a pending switch.
        if (c.pending) {
          this.#withdraw(c.pending).catch(() => {}); // not awaited: answer the click first
          this.db.clearPendingScribe(c.id, c.pending.messageId);
          return this.#show(interaction, await this.#section(interaction, this.db.campaign(c.id), 'channels', 'Kept the current scribe channel; the pending request is withdrawn.'));
        }
        return this.#show(interaction, await this.#section(interaction, c, 'channels'));
      }
      const other = this.db.campaignByScribe(channel.id);
      if (other && other.id !== c.id) throw new SettingsError(`<#${channel.id}> is already the scribe channel of "${other.name}". Each campaign needs its own.`);
      const mine = missing(channel, member, CALLER_SCRIBE_NEEDS);
      if (mine.length) throw new SettingsError(`You need ${mine.join(' and ')} in <#${channel.id}> to pick it.`);
      const bot = missing(channel, interaction.guild.members.me, SCRIBE_NEEDS);
      if (bot.length) throw new SettingsError(`Cuckoo needs ${bot.join(', ')} in <#${channel.id}>. Give its role those permissions there first.`);
      await interaction.deferUpdate();
      const reacted = await this.#requestScribe(interaction, c, channel);
      return this.#show(
        interaction,
        await this.#section(
          interaction,
          this.db.campaign(c.id),
          'channels',
          `Posted a request in <#${channel.id}>: react ✅ to it to confirm.${reacted ? '' : ' (Cuckoo couldn\'t add the ✅ itself; add it yourself.)'}`,
        ),
      );
    },
    async mkscribe(interaction, { member, campaign: c }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change this campaign');
      if (c.scribeChannelId || c.pending) throw new SettingsError('This campaign already has a scribe channel.');
      if (this.creating.has(c.id)) throw new SettingsError('Already creating one; give it a moment.');
      const guild = interaction.guild;
      const voice = c.voiceChannelId ? guild.channels.cache.get(c.voiceChannelId) : null;
      const parent = voice?.parent ?? null;
      const me = guild.members.me;
      const canManageChannels = parent ? parent.permissionsFor(me)?.has(PermissionFlagsBits.ManageChannels) : me.permissions.has(PermissionFlagsBits.ManageChannels);
      if (!canManageChannels) {
        throw new SettingsError(
          `Cuckoo needs Manage Channels ${parent ? `in the "${parent.name}" category` : 'on this server'} to create one. ` +
            `Give its role that permission, or re-invite it with this link: ${inviteUrl(this.client.application.id)}`,
        );
      }
      this.creating.add(c.id);
      try {
        await interaction.deferUpdate();
        const taken = new Set(guild.channels.cache.map((ch) => ch.name));
        const channel = await guild.channels.create({
          name: scribeChannelName(c.name, c.id, taken),
          type: ChannelType.GuildText,
          parent: parent?.id,
          topic: `Cuckoo transcripts: ${c.name}`,
          reason: `Cuckoo scribe channel for ${c.name}, requested by ${interaction.user.username}`,
        });
        const bot = missing(channel, me, SCRIBE_NEEDS);
        if (bot.length) {
          throw new SettingsError(`Created <#${channel.id}>, but Cuckoo lacks ${bot.join(', ')} there (the category's permissions). Fix them and pick it as the scribe channel.`);
        }
        await this.#requestScribe(interaction, this.db.campaign(c.id), channel);
        return this.#show(interaction, await this.#section(interaction, this.db.campaign(c.id), 'channels', `Created <#${channel.id}>. React ✅ to Cuckoo's message there to confirm it.`));
      } finally {
        this.creating.delete(c.id);
      }
    },

    // People
    async peopleedit(interaction, { member, campaign: c }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change this campaign');
      const pick = (id, ids) => {
        const s = new UserSelectMenuBuilder().setCustomId(id).setMinValues(0).setMaxValues(LIMITS.perDropdown).setRequired(false);
        if (ids.length) s.setDefaultUsers(ids.slice(0, LIMITS.perDropdown));
        return s;
      };
      return interaction.showModal(
        this.#modal(`ck:peoplesave:${c.id}`, `${c.name}: people`, [
          { label: 'DM(s)', description: 'Transcribed as DM; can change everything in this campaign', users: pick('dms', c.dms) },
          { label: 'Players', description: 'Everyone else in voice is a guest', users: pick('players', c.players.map((p) => p.userId)) },
        ]),
      );
    },
    async peoplesave(interaction, { member, campaign: c }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change this campaign');
      const ids = (id) => [...(interaction.fields.getSelectedUsers(id)?.values() ?? [])].filter((u) => !u.bot).map((u) => u.id);
      const dms = ids('dms');
      const players = ids('players');
      this.db.setPeople(c.id, { dms, players });
      this.sync(c.id);
      const updated = this.db.campaign(c.id);
      // Taking yourself off the DMs can take away your rights to this screen.
      if (!canManage(member, updated, this.db)) return this.#show(interaction, await this.#campaignScreen(interaction, updated, 'Saved. You\'re no longer a DM of this campaign.'));
      return this.#show(interaction, await this.#section(interaction, updated, 'people', 'Saved.'));
    },
    async charfor(interaction, { member, campaign: c }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change this campaign');
      const uid = interaction.values[0];
      const p = c.players.find((x) => x.userId === uid);
      if (!p) return this.#show(interaction, await this.#section(interaction, c, 'people', 'That person is no longer a player.'));
      const old = c.retired.filter((r) => r.userId === uid && r.kind === 'character').map((r) => r.name);
      return this.#show(
        interaction,
        this.#screen(
          `${c.name}: ${await this.displayName(interaction.guild, uid)}`,
          `**Character:** ${p.character ? md(p.character) : '*none yet: shows as their Discord name*'}` +
            (old.length ? `\n-# Played before: ${md(old.join(', '))}. Setting that name again brings back its personas.` : ''),
          [row(button(`ck:charedit:${c.id}:${uid}`, 'Edit', ButtonStyle.Primary), back(`ck:section:${c.id}:people`))],
        ),
      );
    },
    async charedit(interaction, { member, campaign: c, b: uid }) {
      const self = member.id === uid && c.players.some((p) => p.userId === uid);
      if (!canManage(member, c, this.db) && !self) return this.#deny(interaction, 'change that character');
      const p = c.players.find((x) => x.userId === uid);
      return interaction.showModal(
        this.#modal(`ck:charsave:${c.id}:${uid}`, 'Character', [
          { id: 'name', label: 'Character name (empty: their Discord name)', max: LIMITS.name, value: p?.character ?? '' },
        ]),
      );
    },
    async charsave(interaction, { member, campaign: c, b: uid }) {
      const self = member.id === uid && c.players.some((p) => p.userId === uid);
      if (!canManage(member, c, this.db) && !self) return this.#deny(interaction, 'change that character');
      const restored = this.db.setCharacter(c.id, uid, interaction.fields.getTextInputValue('name'));
      this.sync(c.id);
      const note = restored
        ? `Welcome back, ${md(restored.character)}.${restored.personas.length ? ` Personas back too: ${md(restored.personas.join(', '))}.` : ''}${restored.skipped.length ? ` Taken by others since: ${md(restored.skipped.join(', '))}.` : ''}`
        : 'Saved.';
      const updated = this.db.campaign(c.id);
      if (!canManage(member, updated, this.db)) return this.#show(interaction, await this.#campaignScreen(interaction, updated, note));
      return this.#show(interaction, await this.#section(interaction, updated, 'people', note));
    },

    // Schedule
    async slotzone(interaction, { member, campaign: c }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change this campaign');
      return this.#show(interaction, await this.#section(interaction, c, 'schedule', '', { zone: interaction.values[0] }));
    },
    async addslot(interaction, { member, campaign: c, b: zone }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change this campaign');
      const known = zoneChoices(this.config.timezone).find((z) => z.tz === zone);
      const other = zone === OTHER_ZONE;
      const tz = other ? OTHER_ZONE : (known?.tz ?? this.config.timezone);
      return interaction.showModal(
        this.#modal(`ck:slotsave:${c.id}:${tz}`, `${c.name}: add slot`, [
          { id: 'days', label: 'Days', placeholder: 'fri, or mon thu, or weekdays', max: 60, required: true },
          { id: 'start', label: 'Start', description: other ? undefined : `In ${known?.label ?? tz}`, placeholder: '20:00 or 8pm', max: 12, required: true },
          { id: 'end', label: 'End (at or before the start: the next day)', placeholder: 'midnight or 23:30', max: 12, required: true },
          ...(other ? [{ id: 'zone', label: 'Time zone', placeholder: 'e.g. Europe/Berlin', max: 60, required: true }] : []),
        ]),
      );
    },
    async slotsave(interaction, { member, campaign: c, b: zone }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change this campaign');
      const other = zone === OTHER_ZONE;
      let slots;
      try {
        slots = slotsFromForm({
          days: interaction.fields.getTextInputValue('days'),
          start: interaction.fields.getTextInputValue('start'),
          end: interaction.fields.getTextInputValue('end'),
          tz: other ? interaction.fields.getTextInputValue('zone').trim() : zone,
        });
      } catch (err) {
        throw new SettingsError(err.message);
      }
      const keep = { zone: other ? OTHER_ZONE : zone }; // the schedule screen keeps the zone picked
      await interaction.deferUpdate(); // the conflict check covers a year of every campaign on every server
      const campaigns = this.db.campaigns().filter((x) => this.client.guilds.cache.has(x.guildId));
      const clash = findConflict({ campaign: c, newSlots: slots, campaigns, maxSessions: this.config.maxSessions, now: Date.now() });
      if (clash) {
        const where = clash.campaign.guildId === c.guildId ? '' : ` on ${md(this.client.guilds.cache.get(clash.campaign.guildId)?.name ?? 'another server')}`;
        const why = {
          own: 'it overlaps another of this campaign\'s slots',
          server: 'campaigns on one server can\'t overlap (one voice connection per server)',
          limit: this.config.maxSessions === 1 ? 'Cuckoo runs one session at a time' : `Cuckoo runs at most ${this.config.maxSessions} sessions at a time`,
        }[clash.kind];
        const note =
          `⚠ Not added: it clashes with **${md(clash.campaign.name)}**${where}, ${describeSlot(clash.slot, this.config.timezone, Date.now())}, ` +
          `first on ${discordTime(clash.start, 'F')}. (${why}; slots may touch, e.g. one ending at 8 PM and the next starting at 8 PM.)`;
        return this.#show(interaction, await this.#section(interaction, c, 'schedule', note, keep));
      }
      this.db.addSlots(c.id, slots);
      this.sync(c.id);
      const days = slots.map((s) => WEEKDAY_NAMES[s.weekday]).join(', ');
      return this.#show(interaction, await this.#section(interaction, this.db.campaign(c.id), 'schedule', `Added ${days}.`, keep));
    },
    async rmslot(interaction, { member, campaign: c }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change this campaign');
      this.db.removeSlot(c.id, Number(interaction.values[0]));
      this.sync(c.id);
      return this.#show(interaction, await this.#section(interaction, this.db.campaign(c.id), 'schedule', 'Removed.'));
    },

    // Names
    async npcs(interaction, { member, campaign: c }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change NPC names');
      return interaction.showModal(
        this.#modal(`ck:npcsave:${c.id}`, `${c.name}: NPCs`, [
          { id: 'names', label: 'NPC names, one per line', description: 'Several names for one NPC: Percival/Percy', long: true, max: 4000, value: c.npcs.join('\n') },
        ]),
      );
    },
    async npcsave(interaction, { member, campaign: c }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change NPC names');
      this.db.setNpcs(c.id, interaction.fields.getTextInputValue('names').split(/\r?\n/));
      this.sync(c.id);
      return this.#show(interaction, await this.#section(interaction, this.db.campaign(c.id), 'names', 'Saved.'));
    },
    async personasfor(interaction, { member, campaign: c }) {
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'change personas');
      const uid = interaction.values[0];
      const names = c.personas.filter((p) => p.ownerId === uid).map((p) => p.name);
      return this.#show(
        interaction,
        this.#screen(
          `${c.name}: ${await this.displayName(interaction.guild, uid)}'s personas`,
          md(names.join(', ')) || 'None.',
          [row(button(`ck:personaedit:${c.id}:${uid}`, 'Edit', ButtonStyle.Primary), back(`ck:section:${c.id}:names`))],
        ),
      );
    },
    async personaedit(interaction, { member, campaign: c, b: uid }) {
      const self = member.id === uid && c.players.some((p) => p.userId === uid);
      if (!canManage(member, c, this.db) && !self) return this.#deny(interaction, 'change those personas');
      const names = c.personas.filter((p) => p.ownerId === uid).map((p) => p.name);
      return interaction.showModal(
        this.#modal(`ck:personasave:${c.id}:${uid}`, 'Personas', [
          { id: 'names', label: `Up to ${LIMITS.personasPerPlayer}, one per line`, description: 'Companions, pets, servants, talking items. Several names for one: Percival/Percy', long: true, max: 1000, value: names.join('\n') },
        ]),
      );
    },
    async personasave(interaction, { member, campaign: c, b: uid }) {
      const self = member.id === uid && c.players.some((p) => p.userId === uid);
      if (!canManage(member, c, this.db) && !self) return this.#deny(interaction, 'change those personas');
      this.db.setPersonas(c.id, uid, interaction.fields.getTextInputValue('names').split(/\r?\n/));
      this.sync(c.id);
      const updated = this.db.campaign(c.id);
      if (self && !canManage(member, updated, this.db)) return this.#show(interaction, await this.#campaignScreen(interaction, updated, 'Saved.'));
      return this.#show(interaction, await this.#section(interaction, updated, 'names', 'Saved.'));
    },

    // Player self-service
    async mychar(interaction, { member, campaign: c }) {
      return this.handlers.charedit.call(this, interaction, { member, campaign: c, b: member.id });
    },
    async mypersonas(interaction, { member, campaign: c }) {
      return this.handlers.personaedit.call(this, interaction, { member, campaign: c, b: member.id });
    },

    // Voices
    async voicesof(interaction, { member, campaign: c }) {
      const uid = interaction.values[0];
      if (!canManage(member, c, this.db)) return this.#deny(interaction, 'see others\' voices');
      if (!this.#people(c).includes(uid)) {
        return this.#show(interaction, await this.#section(interaction, c, 'voices', '⚠ Pick a DM or one of the players.'));
      }
      await interaction.deferUpdate();
      return this.#show(interaction, await this.#voicesScreen(interaction, c, uid));
    },
    async voicepick(interaction, { member, campaign: c, b: uid }) {
      if (!(await this.#voiceAccess(member, c, uid))) return this.#deny(interaction, 'rename that voice');
      const vid = interaction.values[0];
      return this.#show(
        interaction,
        this.#screen('Rename a voice', 'Give it the name of the character it belongs to. Leaving it empty lets Cuckoo learn the name again.', [
          row(button(`ck:voiceedit:${c.id}:${uid}:${vid}`, 'Rename', ButtonStyle.Primary), back(`ck:voicesback:${c.id}:${uid}`)),
        ]),
      );
    },
    async voicesback(interaction, { member, campaign: c, b: uid }) {
      if (!(await this.#voiceAccess(member, c, uid))) return this.#deny(interaction, 'see those voices');
      await interaction.deferUpdate();
      return this.#show(interaction, await this.#voicesScreen(interaction, c, uid));
    },
    async voiceedit(interaction, { member, campaign: c, b: uid, c: vid }) {
      if (!(await this.#voiceAccess(member, c, uid))) return this.#deny(interaction, 'rename that voice');
      return interaction.showModal(
        this.#modal(`ck:voicesave:${c.id}:${uid}:${vid}`, 'Rename voice', [{ id: 'name', label: 'Character', max: LIMITS.name }]),
      );
    },
    async voicesave(interaction, { member, campaign: c, b: uid, c: vid }) {
      const raw = interaction.fields.getTextInputValue('name');
      const name = raw.trim() ? cleanName(raw, 'Voice name') : null;
      await interaction.deferUpdate();
      // Checked against the worker's list: the voice id must really be this person's, in this campaign.
      if (!(await this.#voiceAccess(member, c, uid, vid))) {
        return this.#show(interaction, await this.#voicesScreen(interaction, c, uid, 'That voice no longer exists (Cuckoo re-learns voices after each session).'));
      }
      let note = name ? `Renamed to ${md(name)}.` : 'Cleared; Cuckoo may learn its name again.';
      // A player names only their own voices, with their character or personas;
      // a new name becomes one of their personas (clash-checked).
      if (name && !canManage(member, c, this.db)) {
        const p = c.players.find((x) => x.userId === uid);
        const own = [p?.character, ...c.personas.filter((x) => x.ownerId === uid).flatMap((x) => aliases(x.name))].filter(Boolean);
        if (!own.some((n) => n.toLowerCase() === name.toLowerCase())) {
          this.db.addPersona(c.id, uid, name);
          this.sync(c.id);
          note += ` Added ${md(name)} to your personas.`;
        }
      }
      const reply = await this.#ask({ type: 'rename_voice', voice_id: Number(vid), name, campaign_id: c.id, user_id: uid });
      if (!reply.updated) note = 'That voice no longer exists (Cuckoo re-learns voices after each session).';
      return this.#show(interaction, await this.#voicesScreen(interaction, c, uid, note));
    },

    // Delete (admins)
    async delyes(interaction, { member, campaign: c }) {
      if (!isAdmin(member, this.db)) return this.#deny(interaction, 'delete campaigns');
      const live = this.scheduler.live(c.guildId);
      if (live?.campaignId === c.id) throw new SettingsError('It\'s being transcribed right now. `/cuckoo stop` it first.');
      this.#withdraw(c.pending).catch(() => {}); // not awaited: answer the click first
      this.db.deleteCampaign(c.id);
      this.sync(c.id); // tells the worker to drop it
      log.info(`campaign "${c.name}" deleted on ${interaction.guild.name}`);
      return this.#show(interaction, await this.#home(interaction, `Deleted "${md(c.name)}".`));
    },

    // Admins (admins)
    async admins(interaction, { member }) {
      if (!isAdmin(member, this.db)) return this.#deny(interaction, 'appoint admins');
      return this.#show(interaction, await this.#adminsScreen(interaction));
    },
    async adminsave(interaction, { member }) {
      if (!isAdmin(member, this.db)) return this.#deny(interaction, 'appoint admins');
      this.db.setAdmins(interaction.guildId, interaction.users.filter((u) => !u.bot).map((u) => u.id), member.id);
      return this.#show(interaction, await this.#adminsScreen(interaction, 'Saved.'));
    },
  };

  async #adminsScreen(interaction, note = '') {
    const guild = interaction.guild;
    const appointed = this.db.admins(guild.id);
    const select = new UserSelectMenuBuilder().setCustomId('ck:adminsave').setPlaceholder('Appointed admins').setMinValues(0).setMaxValues(25);
    if (appointed.length) select.setDefaultUsers(appointed.slice(0, 25));
    const roles = guild.roles.cache
      .filter((r) => r.permissions.has(PermissionFlagsBits.ManageGuild) && !r.managed)
      .map((r) => `<@&${r.id}>`);
    return this.#screen(
      'Admins',
      `${note ? `${note}\n\n` : ''}Admins create and delete campaigns, appoint admins, and can change everything in every campaign.\n` +
        `**Appointed:** ${appointed.length ? appointed.map((id) => `<@${id}>`).join(', ') : '—'}\n` +
        `**Also admins:** everyone with Manage Server${roles.length ? ` (${roles.join(', ')})` : ''}.\n` +
        '-# Appointed admins are kept in transcripts under their Discord name. Manage Server holders who aren\'t listed in a campaign are guests there.',
      [row(select), row(back('ck:home'))],
    );
  }
}
