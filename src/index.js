import {
  ActionRowBuilder,
  Client,
  Events,
  GatewayIntentBits,
  MessageFlags,
  Partials,
  SlashCommandBuilder,
  StringSelectMenuBuilder,
} from 'discord.js';
import { Transcriber } from './transcriber.js';
import { Scheduler } from './scheduler.js';
import { SettingsDb } from './db.js';
import { canManage, inviteUrl, isAdmin } from './permissions.js';
import { discordTime, nextOccurrence } from './schedule.js';
import { Panel } from './panel.js';
import { dmLabel } from './names.js';
import { LineNamer, NAME_EMOJI, nameCommand } from './linenames.js';
import { DELETE_EMOJI, EDIT_EMOJI, LineActions } from './lineactions.js';
import { ServerApprovals } from './approvals.js';
import { log } from './log.js';

// Exit codes: 0 = fatal configuration problem, don't restart (docker-compose
// uses `restart: on-failure`, which only restarts on non-zero exits).
// Non-zero (crash) = Docker restarts the container.
let client = null;
let transcriber = null;
let scheduler = null;

/**
 * Stop for good on a problem retrying can't fix (exit 0, so Docker doesn't
 * restart): a plain headline, then indented details on what to do.
 */
async function fatal(headline, ...details) {
  log.error(`FATAL: ${headline}`);
  for (const line of details) if (line) log.error(`  ${line}`);
  log.error('  Stopping without retry. Fix it, then start Cuckoo again.');
  try {
    await scheduler?.stopAll('fatal error');
  } catch {}
  transcriber?.stop();
  await client?.destroy().catch(() => {});
  process.exit(0);
}

let config;
try {
  ({ config } = await import('./config.js'));
} catch (err) {
  await fatal('Setting missing or invalid', err.message);
}

let db;
try {
  db = new SettingsDb();
} catch (err) {
  await fatal("Can't open the settings database", err.message, 'Check that the data folder is writable.');
}

// Gateway close codes that retrying can never fix.
const FATAL_CLOSE_CODES = {
  4004: 'Bot token rejected',
  4013: 'Gateway intents rejected',
  4014: 'Gateway intents rejected',
};
const INTENTS_HINT = 'Discord refused the gateway intents the bot asked for. Update Cuckoo, or report this as a bug.';

client = new Client({
  // DirectMessages: the replies to 📝 (a DM's text needs no Message Content intent).
  intents: [
    GatewayIntentBits.Guilds,
    GatewayIntentBits.GuildVoiceStates,
    GatewayIntentBits.GuildMessageReactions,
    GatewayIntentBits.DirectMessages,
  ],
  // Partials let reactions on messages from before a restart still arrive.
  partials: [Partials.Message, Partials.Channel, Partials.Reaction, Partials.User],
  // Warn after every 500 refused requests in Discord's 10-minute window (it
  // bans a bot for a while at 10,000).
  rest: { invalidRequestWarningInterval: 500 },
});
// discord.js waits out rate limits by itself; these lines only make them visible.
client.rest.on('response', (request, response) => {
  if (response.status !== 429) return;
  log.warn(
    `Discord rate limit on ${request.method.toUpperCase()} ${request.route}: retry after ` +
      `${response.headers.get('retry-after') ?? '?'} s (scope ${response.headers.get('x-ratelimit-scope') ?? '?'})`,
  );
});
client.rest.on('invalidRequestWarning', ({ count, remainingTime }) =>
  log.warn(`${count} refused Discord requests in the last 10 minutes (window resets in ${Math.round(remainingTime / 1000)} s)`),
);

// ---------------------------------------------------------------------------
// The worker learns per campaign, so it's told every campaign's people and
// names: all of them whenever it (re)starts, before any other request, and
// each one again after any edit.

function campaignMessage(c) {
  const personas = {};
  for (const p of c.personas) (personas[p.ownerId] ??= []).push(p.name);
  const retired = {};
  for (const r of c.retired) if (r.kind === 'character') (retired[r.userId] ??= []).push(r.name);
  return {
    type: 'campaign',
    campaign_id: c.id,
    dms: c.dms,
    players: c.players.map((p) => p.userId),
    characters: Object.fromEntries(c.players.filter((p) => p.character).map((p) => [p.userId, p.character])),
    personas,
    npcs: c.npcs,
    vocabulary: c.vocabulary,
    prompt: c.prompt,
    retired,
    added_at: Object.fromEntries(c.players.map((p) => [p.userId, p.addedAt])),
  };
}

/** Tells the worker about a campaign after an edit (or that it's gone). */
function syncCampaign(id) {
  const c = db.campaign(id);
  const msg = c ? campaignMessage(c) : { type: 'drop_campaign', campaign_id: id };
  transcriber.request(msg).catch((err) => log.warn(`could not update the transcriber about campaign ${id}:`, err.message));
  scheduler?.changed(id);
}

transcriber = new Transcriber(config.worker);
transcriber.on('fatal', () =>
  fatal('Transcription setting invalid', 'See the "[worker] ERROR:" line above and fix it in cuckoo.ini.'),
);
transcriber.on('ready', async () => {
  try {
    for (const c of db.campaigns()) await transcriber.request(campaignMessage(c), undefined, { now: true });
  } catch (err) {
    log.warn('could not send the campaigns to the transcriber:', err.message);
    return; // it exited again; the next "ready" retries
  }
  transcriber.release();
  // A worker restarted mid-session: tell it which sessions are running, so it keeps Whisper loaded for them.
  for (const s of scheduler.sessions.values()) {
    if (!s.ended && s.poster) { // past its own session_start (sent just before the poster is made)
      transcriber.request({ type: 'session_start', session_id: s.sessionId, campaign_id: s.campaignId }).catch(() => {});
    }
  }
  maybeStartScheduler();
});

let discordReady = false;
function maybeStartScheduler() {
  if (discordReady && transcriber.open) scheduler.start();
}

/** The worker heard a returning player's old character: restore it if it's still theirs to have. */
function characterBack(campaignId, userId, name) {
  const restored = db.restoreFromSpeech(campaignId, userId, name);
  if (!restored) return false;
  log.info(`campaign ${campaignId}: a returning player's character "${restored.character}" is back`);
  syncCampaign(campaignId);
  return true;
}

scheduler = new Scheduler({ client, db, config, transcriber, onCharacterBack: characterBack });
const panel = new Panel({ client, db, config, transcriber, scheduler, syncCampaign });
const lineNamer = new LineNamer({ client, db, transcriber, displayName: (guild, id) => panel.displayName(guild, id) });
const lineActions = new LineActions({ client, db, transcriber, syncCampaign });
const approvals = new ServerApprovals({ client, db, onApproved: () => scheduler.tick() });

// ---------------------------------------------------------------------------
// Reactions: 🎭/💬 teach in/out of character; 🏷️ names a line's voice; ❌
// deletes and 📝 edits a line; ✅ confirms a scribe channel.

const REACTION_LABELS = { '🎭': 'ic', '💬': 'ooc' };
const plain = (emoji) => emoji?.replace(/\uFE0F/g, ''); // 🏷️ comes with or without its variation selector

client.on(Events.MessageReactionAdd, async (reaction, user) => {
  try {
    if (user.bot) return;
    const emoji = reaction.emoji.name;
    const naming = plain(emoji) === plain(NAME_EMOJI);
    const action = [DELETE_EMOJI, EDIT_EMOJI].find((e) => plain(e) === plain(emoji));
    if (emoji !== '✅' && !naming && !action && !REACTION_LABELS[emoji]) return;
    if (reaction.partial) await reaction.fetch();
    const message = reaction.message.partial ? await reaction.message.fetch() : reaction.message;
    if (message.author?.id !== client.user.id) return;
    if (message.guildId && !approvals.approved(message.guildId)) return; // waiting for the host

    if (emoji === '✅') {
      await panel.confirmScribe(message, user);
      return;
    }
    if (naming) {
      await lineNamer.fromReaction(message, user);
      return;
    }
    if (action) {
      await lineActions.fromReaction(action, message, user);
      return;
    }
    // A transcript line: in a thread of some campaign's scribe channel.
    // (discord.js only reports reactions in threads it has cached: the active
    // ones, which is where live transcripts are.)
    const channel = message.channel;
    if (!channel?.isThread() || !db.campaignByScribe(channel.parentId)) return;
    const reply = await transcriber.request({ type: 'label', message_id: message.id, label: REACTION_LABELS[emoji] });
    log.info(
      reply.updated
        ? `[label] ${user.username} marked a line ${REACTION_LABELS[emoji]}`
        : `[label] ${user.username}'s ${emoji} is on a message that isn't a single stored transcript line (ignored)`,
    );
  } catch (err) {
    log.warn('could not handle a reaction:', err.message);
  }
});

// Private messages: the replies to 📝.
client.on(Events.MessageCreate, async (message) => {
  if (message.guildId || message.author.bot) return;
  try {
    await lineActions.onDirectMessage(message);
  } catch (err) {
    log.warn('could not handle a private message:', err.message);
  }
});

// ---------------------------------------------------------------------------
// Commands, registered per server.

const command = new SlashCommandBuilder()
  .setName('cuckoo')
  .setDescription('Live D&D transcription')
  .addSubcommand((s) => s.setName('setup').setDescription('Campaigns, people, names, channels and session times'))
  .addSubcommand((s) => s.setName('start').setDescription("Start the campaign whose voice channel you're in"))
  .addSubcommand((s) => s.setName('stop').setDescription('Stop transcribing on this server'))
  .addSubcommand((s) => s.setName('status').setDescription('What Cuckoo is doing, and what it has learned'));

async function registerCommands(guild) {
  try {
    await guild.commands.set([command.toJSON(), nameCommand.toJSON()]);
    log.info(`registered /cuckoo and "Name this voice" in ${guild.name}`);
  } catch (err) {
    log.error(`can't register /cuckoo in ${guild.name}: ${err.message}. Re-invite: ${inviteUrl(client.application.id)}`);
  }
}

client.once(Events.ClientReady, async (c) => {
  log.info(`logged in as ${c.user.tag}; invite link: ${inviteUrl(c.application.id)}`);
  const guilds = [...c.guilds.cache.values()];
  if (!guilds.length) log.info('not in any server yet: invite the bot with the link above, then run /cuckoo setup there.');
  // In the background: Discord rate-limits command registration (e.g. after a
  // quick restart), and waiting for it must not hold up the scheduler.
  Promise.all(guilds.map((guild) => registerCommands(guild))).catch(() => {});
  // Before the scheduler: servers from before approvals existed are approved here.
  await approvals.start().catch((err) => log.warn('server approvals failed to start:', err.message));
  discordReady = true;
  maybeStartScheduler();
});

client.on(Events.GuildCreate, (guild) => {
  log.info(`joined ${guild.name}`);
  registerCommands(guild); // even while waiting, so /cuckoo can say so
  approvals.onJoin(guild).catch((err) => log.warn(`could not ask about ${guild.name}:`, err.message));
});

client.on(Events.GuildDelete, (guild) => {
  log.info(`no longer in ${guild.name ?? guild.id}`);
  approvals.onLeave(guild).catch(() => {});
});

client.on(Events.VoiceStateUpdate, () => scheduler.tick());

// A deleted channel is forgotten, so the panel shows it as missing.
client.on(Events.ChannelDelete, (channel) => {
  for (const c of db.campaigns(channel.guildId)) {
    if (c.voiceChannelId === channel.id) db.setVoiceChannel(c.id, null);
    if (c.scribeChannelId === channel.id) db.clearScribe(c.id);
    if (c.pending?.channelId === channel.id) db.clearPendingScribe(c.id);
  }
});

const ephemeral = (content, extra = {}) => ({ content, flags: MessageFlags.Ephemeral, allowedMentions: { parse: [] }, ...extra });

client.on(Events.InteractionCreate, async (interaction) => {
  // The host's Approve / Leave, in a DM.
  if (interaction.isButton() && interaction.customId.startsWith('ckh:')) {
    return approvals.handle(interaction).catch((err) => log.error('server approval failed:', err.message));
  }
  // Servers only, and only once discord.js has the server cached (guild, member permissions, the bot's member).
  if (!interaction.inCachedGuild()) return;
  // A server the host hasn't approved: nothing but a note that it's waiting.
  if (!approvals.approved(interaction.guildId)) {
    return approvals.waiting(interaction).catch((err) => log.warn('could not answer a waiting server:', err.message));
  }
  try {
    if (interaction.isChatInputCommand() && interaction.commandName === 'cuckoo') {
      const sub = interaction.options.getSubcommand();
      if (sub === 'setup') return await panel.open(interaction);
      if (sub === 'start') return await startCommand(interaction);
      if (sub === 'stop') return await stopCommand(interaction);
      if (sub === 'status') return await statusCommand(interaction);
    }
    if (interaction.isMessageContextMenuCommand() && interaction.commandName === nameCommand.name) {
      return await lineNamer.fromCommand(interaction);
    }
    if ((interaction.isMessageComponent() || interaction.isModalSubmit()) && interaction.customId.startsWith('cl:')) {
      return await lineNamer.handle(interaction);
    }
    if (interaction.isStringSelectMenu() && interaction.customId === 'ck:start') {
      const c = db.campaign(Number(interaction.values[0]));
      return await doStart(interaction, c);
    }
    if ((interaction.isMessageComponent() || interaction.isModalSubmit()) && interaction.customId.startsWith('ck:')) {
      return await panel.handle(interaction);
    }
  } catch (err) {
    log.error(`interaction ${interaction.customId ?? interaction.commandName} failed:`, err.message);
    const content = `Something went wrong: ${err.message}`;
    if (interaction.deferred || interaction.replied) await interaction.followUp(ephemeral(content)).catch(() => {});
    else await interaction.reply(ephemeral(content)).catch(() => {});
  }
});

async function startCommand(interaction) {
  const member = await interaction.guild.members.fetch(interaction.user.id);
  const startable = db.campaigns(interaction.guildId).filter((c) => canManage(member, c, db));
  const here = startable.filter((c) => c.voiceChannelId && c.voiceChannelId === member.voice.channelId);
  if (!here.length) {
    const list = startable.length
      ? startable.map((c) => `- **${c.name}**: ${c.voiceChannelId ? `<#${c.voiceChannelId}>` : 'no voice channel yet'}`).join('\n')
      : 'There are none you can start: DMs and admins start campaigns.';
    return interaction.reply(ephemeral(`Join the campaign's voice channel first.\n${list}`.slice(0, 1990)));
  }
  if (here.length === 1) return doStart(interaction, here[0]);
  const menu = new StringSelectMenuBuilder()
    .setCustomId('ck:start')
    .setPlaceholder('Which campaign?')
    .addOptions(here.slice(0, 25).map((c) => ({ label: c.name, value: String(c.id) })));
  return interaction.reply(
    ephemeral('Several campaigns use this voice channel.', { components: [new ActionRowBuilder().addComponents(menu)] }),
  );
}

async function doStart(interaction, c) {
  const member = await interaction.guild.members.fetch(interaction.user.id);
  if (!c || c.guildId !== interaction.guildId || !canManage(member, c, db)) {
    return interaction.reply(ephemeral('Only that campaign\'s DM or an admin can start it.'));
  }
  // From the "Which campaign?" dropdown: update that message, so the dropdown goes away.
  if (interaction.isMessageComponent()) await interaction.deferUpdate();
  else await interaction.deferReply({ flags: MessageFlags.Ephemeral });
  const result = await scheduler.startManual(interaction.guild, c);
  const note = result.ok && transcriber.state !== 'ready' ? ' The transcriber is still loading; speech is held meanwhile.' : '';
  await interaction.editReply({ content: result.message + note, components: [], allowedMentions: { parse: [] } });
}

async function stopCommand(interaction) {
  const s = scheduler.live(interaction.guildId);
  if (!s) return interaction.reply(ephemeral('Not transcribing on this server.'));
  const member = await interaction.guild.members.fetch(interaction.user.id);
  const c = db.campaign(s.campaignId);
  // Anyone in that voice channel may stop it (a privacy escape); so may its DM and admins.
  const allowed = member.voice.channelId === s.voiceChannel.id || (c && canManage(member, c, db)) || isAdmin(member, db);
  if (!allowed) return interaction.reply(ephemeral(`Only people in <#${s.voiceChannel.id}>, its DMs or an admin can stop it.`));
  await interaction.deferReply({ flags: MessageFlags.Ephemeral });
  await scheduler.stopCommand(interaction.guildId, member.displayName);
  await interaction.editReply(
    `Stopped. Cuckoo won't rejoin ${c ? `"${c.name}"` : 'it'} until ${s.occurrence ? 'this slot ends or ' : ''}the voice channel empties.`,
  );
}

async function statusCommand(interaction) {
  await interaction.deferReply({ flags: MessageFlags.Ephemeral });
  const member = await interaction.guild.members.fetch(interaction.user.id);
  const w = transcriber.info;
  const lines = [
    `Transcriber: ${transcriber.state}${w ? ` (${w.model} on ${w.device}, ${w.compute_type}${w.on_demand ? '; on the GPU only while a session runs' : ''})` : ''}, queue ${transcriber.queueLength}.`,
  ];
  const s = scheduler.live(interaction.guildId);
  const now = Date.now();
  let campaigns;
  if (s) {
    const c = db.campaign(s.campaignId);
    lines.unshift(
      `Recording **${c?.name ?? 'a deleted campaign'}** in <#${s.voiceChannel.id}>, ${s.utterances} lines so far` +
        `${s.manual ? ' (started by hand)' : s.occurrence ? `; slot ends ${discordTime(s.occurrence.end, 't')}` : ''}.`,
    );
    campaigns = c ? [c] : [];
  } else {
    lines.unshift('Not recording on this server.');
    campaigns = db
      .campaigns(interaction.guildId)
      .filter((c) => c.dms.includes(member.id) || c.players.some((p) => p.userId === member.id) || isAdmin(member, db));
  }
  for (const c of campaigns) {
    const next = nextOccurrence(c.slots, now);
    lines.push('', `**${c.name}**: next session ${next ? discordTime(next.start, 'F') : 'not scheduled'}`);
    if (!canManage(member, c, db)) continue; // learning details: the DM and admins
    try {
      const learn = await transcriber.request({ type: 'status', campaign_id: c.id });
      lines.push(`In/out of character: ${learn.intent}`);
      for (const [userId, status] of Object.entries(learn.voices ?? {})) {
        const label = c.dms.includes(userId) ? dmLabel(c, await panel.displayName(interaction.guild, userId)) : (c.players.find((p) => p.userId === userId)?.character ?? (await panel.displayName(interaction.guild, userId)));
        lines.push(`Voice, ${label}: ${status}`);
      }
    } catch (err) {
      lines.push(`Learning status unavailable: ${err.message}`);
    }
  }
  await interaction.editReply({ content: lines.join('\n').slice(0, 1990), allowedMentions: { parse: [] } });
}

// ---------------------------------------------------------------------------
// Shutdown and login

let shuttingDown = false;
async function shutdown(signal) {
  if (shuttingDown) return;
  shuttingDown = true;
  log.info(`${signal} received, shutting down`);
  await scheduler.stopAll('bot restarting').catch((err) => log.error(err.message));
  transcriber.stop();
  db.close();
  await client.destroy();
  process.exit(0);
}
process.on('SIGINT', () => shutdown('SIGINT'));
process.on('SIGTERM', () => shutdown('SIGTERM'));

// A token reset while running closes the gateway with 4004; discord.js won't
// reconnect, so treat it as fatal rather than idling forever.
client.on(Events.ShardDisconnect, (event) => {
  const reason = FATAL_CLOSE_CODES[event.code];
  if (!reason) return;
  fatal(
    reason,
    `Discord closed the connection (code ${event.code}).`,
    event.code === 4004 ? 'The token was probably reset. Put the new one in DISCORD_TOKEN.' : INTENTS_HINT,
  );
});

function tokenHint(token) {
  if (/^[0-9a-f]{64}$/i.test(token)) {
    return 'DISCORD_TOKEN looks like the app\'s Public Key (64 hex chars). Use the Bot token: Developer Portal -> Bot -> Reset Token.';
  }
  if (/^\d{17,20}$/.test(token)) return 'DISCORD_TOKEN looks like an ID. Use the Bot token: Developer Portal -> Bot -> Reset Token.';
  if (/^bot\s/i.test(token)) return 'Remove the "Bot " prefix from DISCORD_TOKEN.';
  if (/^["']|["']$/.test(token)) return 'Remove the quotes around DISCORD_TOKEN.';
  return 'Check DISCORD_TOKEN: Developer Portal -> Bot -> Reset Token, paste without quotes.';
}

transcriber.start();
try {
  await client.login(config.token);
} catch (err) {
  if (err.code === 'TokenInvalid') await fatal('Bot token rejected', tokenHint(config.token));
  if (err.code === 'DisallowedIntents') await fatal('Gateway intents rejected', INTENTS_HINT);
  if (['ENOTFOUND', 'EAI_AGAIN', 'ECONNREFUSED', 'ECONNRESET', 'ETIMEDOUT', 'UND_ERR_CONNECT_TIMEOUT'].includes(err.code ?? err.cause?.code)) {
    log.error("ERROR: Can't reach Discord");
    log.error(`  ${err.message}. Check the network connection; Docker retries on its own.`);
    process.exit(1);
  }
  throw err; // anything else is a crash: Docker retries
}
