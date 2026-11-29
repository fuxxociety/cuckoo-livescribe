// The host approves each server. Cuckoo runs on its host's computer, so when
// someone adds the bot to a server, the host (whoever owns the bot application
// in the Developer Portal) gets a DM with Approve and Deny. Until the host
// approves, Cuckoo does nothing there: commands only say it's waiting, and the
// scheduler never joins voice. Unanswered, it leaves after PENDING_DAYS.
//
// The check runs in this process, under this bot's token: someone running their
// own copy of Cuckoo has their own bot application, and approves for it.
//
// Custom ids (on the host's DM): "ckh:<approve|deny>:<guild id>".
import { ActionRowBuilder, AuditLogEvent, ButtonBuilder, ButtonStyle, MessageFlags, PermissionFlagsBits, Team, escapeMarkdown } from 'discord.js';
import { log } from './log.js';

const PENDING_DAYS = 3;
const PENDING_MS = PENDING_DAYS * 86_400_000;
const CHECK_MS = 60 * 60_000; // unanswered requests: retried, or left once too old
const md = (s) => escapeMarkdown(String(s ?? ''));
const day = (ms) => `<t:${Math.floor(ms / 1000)}:D>`;

export class ServerApprovals {
  constructor({ client, db, onApproved }) {
    this.client = client;
    this.db = db;
    this.onApproved = onApproved; // (guild) => void
    this.host = null; // the bot application's owner (a Team's owner for team apps)
  }

  /** Once logged in: find the host, take over servers from before this feature, ask about new ones. */
  async start() {
    try {
      const app = await this.client.application.fetch();
      this.host = app.owner instanceof Team ? (app.owner.owner?.user ?? null) : app.owner;
    } catch (err) {
      log.warn('could not look up the bot application\'s owner:', err.message);
    }
    if (!this.host) log.warn('no owner found for the bot application: new servers stay waiting for approval');
    const guilds = [...this.client.guilds.cache.values()];
    // Upgrading: servers the bot was already in count as approved.
    if (!this.db.meta('servers_seeded')) {
      for (const g of guilds) this.db.approveServer(g.id);
      this.db.setMeta('servers_seeded', '1');
      if (guilds.length) log.info(`servers approved on upgrade: ${guilds.map((g) => g.name).join(', ')}`);
    }
    // Added while the bot was offline: ask now.
    for (const g of guilds) if (!this.db.server(g.id)) await this.onJoin(g);
    await this.#check();
    setInterval(() => this.#check().catch((err) => log.warn('server approval check failed:', err.message)), CHECK_MS).unref?.();
  }

  approved(guildId) {
    return this.db.serverApproved(guildId);
  }

  /** The bot was added to a server. */
  async onJoin(guild) {
    if (this.db.server(guild.id)) return;
    // The host's own server needs no asking.
    if (this.host && guild.ownerId === this.host.id) {
      this.db.approveServer(guild.id);
      log.info(`server approved: ${guild.name} is owned by this bot's host`);
      this.onApproved?.(guild);
      return;
    }
    this.db.addPendingServer(guild.id, await this.#addedBy(guild));
    log.info(`added to ${guild.name} (${guild.id}): waiting for the host's approval`);
    await this.#ask(guild);
  }

  /** The bot left or was removed. */
  async onLeave(guild) {
    const s = this.db.server(guild.id);
    if (!s) return;
    this.db.forgetServer(guild.id);
    if (s.status === 'pending') await this.#close(s, `Cuckoo was removed from **${md(guild.name)}** before you answered.`);
  }

  /**
   * Someone used Cuckoo in a server that isn't approved: tells them it's
   * waiting, then, if nobody was known to have asked yet, names them in the
   * host's DM.
   */
  async waiting(interaction) {
    const content = 'Cuckoo runs on its host\'s computer, and this server is waiting for the host\'s approval. Until then it does nothing here.';
    if (interaction.isRepliable()) await interaction.reply({ content, flags: MessageFlags.Ephemeral }).catch(() => {});
    const s = this.db.server(interaction.guildId);
    if (s && this.db.setServerRequester(interaction.guildId, interaction.user.id)) await this.#ask(interaction.guild, { update: true });
  }

  /** Approve / Deny on the host's DM. Deny makes Cuckoo leave that server. */
  async handle(interaction) {
    const [, action, guildId] = interaction.customId.split(':');
    if (!this.host || interaction.user.id !== this.host.id) {
      return interaction.reply({ content: 'Only this bot\'s host can answer this.', flags: MessageFlags.Ephemeral });
    }
    const guild = this.client.guilds.cache.get(guildId);
    const s = this.db.server(guildId);
    if (!guild || !s) return interaction.update({ content: `${interaction.message.content}\n\nCuckoo is no longer in that server.`, components: [] });
    if (s.status === 'approved') return interaction.update({ components: [] });
    if (action === 'approve') {
      this.db.approveServer(guildId);
      log.info(`server approved by the host: ${guild.name} (${guild.id})`);
      await interaction.update({ content: `✅ You approved Cuckoo on **${md(guild.name)}**. They can set it up with \`/cuckoo setup\`.`, components: [] });
      this.onApproved?.(guild);
      return;
    }
    await interaction.update({ content: `You denied Cuckoo on **${md(guild.name)}**, and it left that server.`, components: [] });
    this.db.forgetServer(guildId);
    await guild.leave().catch((err) => log.warn(`could not leave ${guild.name}:`, err.message));
    log.info(`left ${guild.name} (${guild.id}): the host denied it`);
  }

  // -------------------------------------------------------------------------

  /** Who added the bot, from the server's audit log: only if Cuckoo may read it (View Audit Log). */
  async #addedBy(guild) {
    if (!guild.members.me?.permissions.has(PermissionFlagsBits.ViewAuditLog)) return null;
    const logs = await guild.fetchAuditLogs({ type: AuditLogEvent.BotAdd, limit: 10 }).catch(() => null);
    return logs?.entries.find((e) => e.targetId === this.client.user.id)?.executorId ?? null;
  }

  async #who(guild, userId) {
    if (!userId) return null;
    const user = await this.client.users.fetch(userId).catch(() => null);
    return `${md(user?.username ?? 'unknown user')} (ID ${userId})`;
  }

  async #text(guild, s) {
    const owner = await this.#who(guild, guild.ownerId);
    const by = await this.#who(guild, s.requestedBy);
    return (
      `⚠️ **${by ?? 'Someone'} requested to install Cuckoo on their server "${md(guild.name)}".**\n` +
      `Server ID ${guild.id} · owner ${owner ?? 'unknown'} · ${guild.memberCount ?? '?'} members\n` +
      'It would use resources on your local computer: your GPU while they transcribe, and your disk for what Cuckoo learns about their voices.\n' +
      '**Do not allow it if you do not recognize the request.**\n' +
      (by ? '' : '-# Discord doesn\'t tell Cuckoo who added it; the first person to try /cuckoo there will be named here.\n') +
      `-# Cuckoo leaves that server by itself on ${day(s.joinedAt + PENDING_MS)} if you don't answer.`
    );
  }

  /** Sends the host the request (or, with update, rewrites the one sent). */
  async #ask(guild, { update = false } = {}) {
    const s = this.db.server(guild.id);
    if (!s || s.status !== 'pending' || !this.host) return;
    const payload = {
      content: await this.#text(guild, s),
      components: [
        new ActionRowBuilder().addComponents(
          new ButtonBuilder().setCustomId(`ckh:approve:${guild.id}`).setLabel('Approve').setStyle(ButtonStyle.Success),
          new ButtonBuilder().setCustomId(`ckh:deny:${guild.id}`).setLabel('Deny').setStyle(ButtonStyle.Danger),
        ),
      ],
      allowedMentions: { parse: [] },
    };
    if (s.request) {
      if (!update) return;
      const channel = await this.client.channels.fetch(s.request.channelId).catch(() => null);
      const message = await channel?.messages.fetch(s.request.messageId).catch(() => null);
      if (message) {
        await message.edit(payload).catch(() => {});
        return;
      }
    }
    try {
      const dm = await this.host.send(payload);
      this.db.setServerRequest(guild.id, dm.channel.id, dm.id);
    } catch (err) {
      log.warn(
        `could not DM this bot's host (${this.host.username}) about ${guild.name} (${guild.id}): ${err.message}. ` +
          'It stays waiting; Cuckoo tries again every hour. The host must share a server with the bot and accept its DMs.',
      );
    }
  }

  /** Rewrites a request DM once it's no longer open. */
  async #close(s, text) {
    if (!s.request) return;
    const channel = await this.client.channels.fetch(s.request.channelId).catch(() => null);
    const message = await channel?.messages.fetch(s.request.messageId).catch(() => null);
    await message?.edit({ content: text, components: [], allowedMentions: { parse: [] } }).catch(() => {});
  }

  /** Hourly: unanswered requests are sent again if they never arrived, and left once too old. */
  async #check(now = Date.now()) {
    for (const s of this.db.pendingServers()) {
      const guild = this.client.guilds.cache.get(s.guildId);
      if (!guild) {
        this.db.forgetServer(s.guildId);
        continue;
      }
      if (now - s.joinedAt >= PENDING_MS) {
        this.db.forgetServer(s.guildId);
        await this.#close(s, `Cuckoo left **${md(guild.name)}**: you didn't answer within ${PENDING_DAYS} days.`);
        await guild.leave().catch((err) => log.warn(`could not leave ${guild.name}:`, err.message));
        log.info(`left ${guild.name} (${guild.id}): not approved within ${PENDING_DAYS} days`);
      } else if (!s.request) {
        await this.#ask(guild);
      }
    }
  }
}
