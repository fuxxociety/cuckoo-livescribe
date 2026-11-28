import {
  ChannelType,
  Client,
  Events,
  GatewayIntentBits,
  Partials,
  PermissionFlagsBits,
  MessageFlags,
  SlashCommandBuilder,
} from 'discord.js';
import { Transcriber } from './transcriber.js';
import { ScribeSession } from './session.js';
import { log } from './log.js';
import { formatDays, loadSettings, parseDays, saveSettings, today } from './settings.js';

// Exit codes: 0 = fatal configuration problem, don't restart (docker-compose
// uses `restart: on-failure`, which only restarts on non-zero exits).
// Non-zero (crash) = Docker restarts the container.
let client = null;
let transcriber = null;

/**
 * Stop for good on a problem retrying can't fix (exit 0, so Docker doesn't
 * restart): a plain headline, then indented details on what to do.
 */
async function fatal(headline, ...details) {
  log.error(`FATAL: ${headline}`);
  for (const line of details) if (line) log.error(`  ${line}`);
  log.error('  Stopping without retry. Fix it, then start Cuckoo again.');
  try {
    await stopSession('fatal error');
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

// Gateway close codes that retrying can never fix.
const FATAL_CLOSE_CODES = {
  4004: 'Bot token rejected',
  4013: 'Gateway intents rejected',
  4014: 'Gateway intents rejected',
};
const INTENTS_HINT = 'Discord refused the gateway intents the bot asked for. Update Cuckoo, or report this as a bug.';

client = new Client({
  intents: [GatewayIntentBits.Guilds, GatewayIntentBits.GuildVoiceStates, GatewayIntentBits.GuildMessageReactions],
  // Partials let reactions on messages from before a restart still arrive.
  partials: [Partials.Message, Partials.Channel, Partials.Reaction, Partials.User],
});

const REACTION_LABELS = { '🎭': 'ic', '💬': 'ooc' };

client.on(Events.MessageReactionAdd, async (reaction, user) => {
  try {
    const label = REACTION_LABELS[reaction.emoji.name];
    if (!label || user.bot) return;
    if (reaction.partial) await reaction.fetch();
    const message = reaction.message.partial ? await reaction.message.fetch() : reaction.message;
    if (message.guildId !== config.guildId || message.author?.id !== client.user.id) return;
    const reply = await transcriber.request({ type: 'label', message_id: message.id, label });
    log.info(
      reply.updated
        ? `[label] ${user.username} marked a line ${label}`
        : `[label] ${user.username} reacted ${reaction.emoji.name} on a message that isn't a single transcript line (ignored)`,
    );
  } catch (err) {
    log.warn('could not record reaction label:', err.message);
  }
});
transcriber = new Transcriber(config.worker);
transcriber.on('fatal', () =>
  fatal('Transcription setting invalid', 'See the "[worker] ERROR:" line above and fix it in cuckoo.ini.'),
);

let session = null;
let starting = null; // Promise while a session is connecting
let leaveTimer = null;
// After a manual /cuckoo stop, don't auto-rejoin until the channel empties.
let suppressAutoJoin = false;

const scribeCommand = new SlashCommandBuilder()
  .setName('cuckoo')
  .setDescription('Live transcription of the voice channel')
  .addSubcommand((s) =>
    s
      .setName('start')
      .setDescription('Join voice and start transcribing')
      .addChannelOption((o) =>
        o
          .setName('channel')
          .setDescription('Voice channel (default: yours, or the configured one)')
          .addChannelTypes(ChannelType.GuildVoice, ChannelType.GuildStageVoice),
      ),
  )
  .addSubcommand((s) => s.setName('stop').setDescription('Stop transcribing and leave voice'))
  .addSubcommand((s) =>
    s
      .setName('sessionday')
      .setDescription('Set the day(s) Cuckoo auto-joins; /cuckoo start works any day')
      .addStringOption((o) =>
        o
          .setName('days')
          .setDescription('e.g. "Friday" or "Monday, Thursday"; "none" turns auto-join off. Leave empty to show.')
          .setMaxLength(100),
      ),
  )
  .addSubcommand((s) => s.setName('status').setDescription('Show recording, transcriber and learning status'));

function humansIn(channel) {
  return channel ? channel.members.filter((m) => !m.user.bot).size : 0;
}

async function startSession(guild, voiceChannel) {
  if (session) return session;
  if (starting) return starting;
  const scribeChannel = await guild.channels.fetch(config.scribeChannelId);
  if (!scribeChannel?.isTextBased()) throw new Error('SCRIBE_CHANNEL_ID is not a text channel this bot can see');

  const s = new ScribeSession({
    guild,
    voiceChannel,
    scribeChannel,
    transcriber,
    config,
    onEnded: (ended) => {
      if (session === ended) session = null;
    },
  });
  starting = s
    .start()
    .then(() => {
      session = s;
      return s;
    })
    .finally(() => {
      starting = null;
    });
  return starting;
}

async function stopSession(reason) {
  clearTimeout(leaveTimer);
  leaveTimer = null;
  if (starting) await starting.catch(() => {});
  if (session) await session.stop(reason);
}

// Auto-join only happens on the session day(s), in SCRIBE_TIMEZONE.
// /cuckoo start ignores this and joins any day.
let settings = loadSettings();

function sessionDays() {
  return settings.sessionDays ?? [];
}

/** Admin commands: [group] admins, the DM, or anyone with Manage Server. */
function canAdminister(member) {
  return (
    config.admins.has(member.id) ||
    member.id === config.dmId ||
    member.permissions.has(PermissionFlagsBits.ManageGuild)
  );
}

function isSessionDay() {
  return sessionDays().includes(today(config.timezone));
}

async function evaluateAutoJoin(guild) {
  if (session) {
    if (humansIn(session.voiceChannel) === 0) {
      if (!leaveTimer) {
        leaveTimer = setTimeout(() => {
          leaveTimer = null;
          if (session && humansIn(session.voiceChannel) === 0) stopSession('voice channel empty');
        }, config.autoLeaveGraceSec * 1000);
      }
    } else if (leaveTimer) {
      clearTimeout(leaveTimer);
      leaveTimer = null;
    }
    return;
  }

  const watched = guild.channels.cache.get(config.voiceChannelId);
  const humans = humansIn(watched);
  if (humans === 0) suppressAutoJoin = false;
  if (!config.autoJoin || suppressAutoJoin || starting || !isSessionDay()) return;
  if (humans >= config.autoJoinMinUsers) {
    log.info(`auto-joining: ${humans} people in #${watched.name}`);
    try {
      await startSession(guild, watched);
    } catch (err) {
      log.error('auto-join failed:', err.message);
      suppressAutoJoin = true; // avoid a retry loop; clears when the channel empties
    }
  }
}

const inviteUrl = (appId) =>
  `https://discord.com/oauth2/authorize?client_id=${appId}&scope=bot+applications.commands&permissions=309238762496`;

client.once(Events.ClientReady, async (c) => {
  log.info(`logged in as ${c.user.tag}`);

  // Misconfigured IDs or a missing invite can't be fixed by retrying: halt.
  let guild;
  try {
    guild = await c.guilds.fetch(config.guildId);
  } catch (err) {
    if (err.code === 10004 || err.code === 50001) {
      await fatal(
        'Bot not in the server',
        `GUILD_ID ${config.guildId}: ${err.message}.`,
        `Check GUILD_ID, or invite the bot: ${inviteUrl(c.application.id)}`,
      );
    }
    throw err;
  }

  for (const [name, id, wantVoice] of [
    ['VOICE_CHANNEL_ID', config.voiceChannelId, true],
    ['SCRIBE_CHANNEL_ID', config.scribeChannelId, false],
  ]) {
    let channel;
    try {
      channel = await guild.channels.fetch(id);
    } catch (err) {
      if (err.code === 10003 || err.code === 50001) {
        await fatal(
          'Channel not found',
          `${name} ${id}: ${err.message}.`,
          "Check the ID, and that the bot's role can view that channel.",
        );
      }
      throw err;
    }
    if (wantVoice && !channel.isVoiceBased()) {
      await fatal('Wrong channel type', `${name} ${id} (#${channel.name}) is not a voice channel.`);
    }
    if (!wantVoice && (!channel.isTextBased() || channel.isVoiceBased())) {
      await fatal('Wrong channel type', `${name} ${id} (#${channel.name}) is not a text channel.`);
    }
  }

  try {
    await guild.commands.set([scribeCommand.toJSON()]);
  } catch (err) {
    if (err.code === 50001) {
      await fatal(
        "Can't register /cuckoo",
        `Re-invite with the applications.commands scope: ${inviteUrl(c.application.id)}`,
      );
    }
    throw err;
  }
  log.info(`registered /cuckoo in ${guild.name}`);
  log.info(
    `auto-join: ${config.autoJoin ? formatDays(sessionDays()) : 'off'}` +
      ` (today is ${today(config.timezone)} in ${config.timezone})`,
  );
  await evaluateAutoJoin(guild);
  // The session day can begin while people are already in voice (no voice
  // event fires then), so re-check every minute.
  setInterval(() => evaluateAutoJoin(guild).catch((err) => log.error('auto-join check failed:', err.message)), 60_000);
});

client.on(Events.VoiceStateUpdate, (oldState, newState) => {
  const guild = newState.guild ?? oldState.guild;
  if (guild.id !== config.guildId) return;
  evaluateAutoJoin(guild).catch((err) => log.error('auto-join check failed:', err.message));
});

client.on(Events.InteractionCreate, async (interaction) => {
  if (!interaction.isChatInputCommand() || interaction.commandName !== 'cuckoo') return;
  if (interaction.guildId !== config.guildId) {
    await interaction.reply({ content: 'Cuckoo is configured for a different server.', flags: MessageFlags.Ephemeral });
    return;
  }
  const sub = interaction.options.getSubcommand();
  try {
    if (sub === 'start') {
      if (session) {
        await interaction.reply({ content: `Already transcribing <#${session.voiceChannel.id}>.`, flags: MessageFlags.Ephemeral });
        return;
      }
      await interaction.deferReply({ flags: MessageFlags.Ephemeral });
      const member = await interaction.guild.members.fetch(interaction.user.id);
      const voiceChannel =
        interaction.options.getChannel('channel') ??
        member.voice.channel ??
        (await interaction.guild.channels.fetch(config.voiceChannelId));
      suppressAutoJoin = false;
      await startSession(interaction.guild, voiceChannel);
      const note = transcriber.state === 'ready' ? '' : ' (transcriber is still loading; speech is queued meanwhile)';
      await interaction.editReply(`Transcribing <#${voiceChannel.id}> into <#${config.scribeChannelId}>${note}.`);
    } else if (sub === 'stop') {
      if (!session && !starting) {
        await interaction.reply({ content: 'Not transcribing right now.', flags: MessageFlags.Ephemeral });
        return;
      }
      await interaction.deferReply({ flags: MessageFlags.Ephemeral });
      suppressAutoJoin = true;
      await stopSession(`stopped by ${interaction.member?.displayName ?? interaction.user.username}`);
      await interaction.editReply('Stopped. Auto-join stays off until the voice channel empties.');
    } else if (sub === 'sessionday') {
      const input = interaction.options.getString('days');
      if (input === null) {
        await interaction.reply({
          content: `Auto-join days: **${formatDays(sessionDays())}**. Today is ${today(config.timezone)}.`,
          flags: MessageFlags.Ephemeral,
        });
        return;
      }
      const member = await interaction.guild.members.fetch(interaction.user.id);
      if (!canAdminister(member)) {
        await interaction.reply({
          content: 'Only bot admins, the DM, or someone with Manage Server can change the session day.',
          flags: MessageFlags.Ephemeral,
        });
        return;
      }
      let days;
      try {
        days = parseDays(input);
      } catch (err) {
        await interaction.reply({ content: `${err.message}. Try "Friday" or "Monday, Thursday".`, flags: MessageFlags.Ephemeral });
        return;
      }
      settings = { ...settings, sessionDays: days };
      saveSettings(settings);
      log.info(`session day set to ${formatDays(days)} by ${interaction.user.username}`);
      await interaction.reply(
        days.length
          ? `Cuckoo will auto-join on **${formatDays(days)}** (${config.timezone}) when ${config.autoJoinMinUsers}+ people are in <#${config.voiceChannelId}>. \`/cuckoo start\` still works any day.`
          : 'Auto-join is off. `/cuckoo start` still works any day.',
      );
      evaluateAutoJoin(interaction.guild).catch(() => {});
    } else if (sub === 'status') {
      await interaction.deferReply({ flags: MessageFlags.Ephemeral });
      const w = transcriber.info;
      const lines = [
        session ? `Recording <#${session.voiceChannel.id}>, ${session.utterances} lines so far.` : 'Not recording.',
        `Transcriber: ${transcriber.state}${w ? ` (${w.model} on ${w.device}, ${w.compute_type})` : ''}, queue ${transcriber.queueLength}.`,
        `Auto-join: ${config.autoJoin ? `${formatDays(sessionDays())} at ${config.autoJoinMinUsers}+ people` : 'off ([activation] auto_join = false)'}` +
          `${suppressAutoJoin ? ' (paused after manual stop)' : ''}; today is ${today(config.timezone)}.`,
      ];
      try {
        const learn = await transcriber.request({ type: 'status' });
        lines.push('', `**In/out of character:** ${learn.intent}`);
        for (const [userId, status] of Object.entries(learn.voices ?? {})) {
          const name =
            config.playerMap.get(userId) ??
            (await interaction.guild.members.fetch(userId).then((m) => m.displayName).catch(() => userId));
          lines.push(`**Voice, ${name}:** ${status}`);
        }
      } catch (err) {
        lines.push('', `Learning status unavailable: ${err.message}`);
      }
      await interaction.editReply(lines.join('\n').slice(0, 1990));
    }
  } catch (err) {
    log.error(`/cuckoo ${sub} failed:`, err.message);
    const content = `Failed: ${err.message}`;
    if (interaction.deferred || interaction.replied) await interaction.editReply(content).catch(() => {});
    else await interaction.reply({ content, flags: MessageFlags.Ephemeral }).catch(() => {});
  }
});

let shuttingDown = false;
async function shutdown(signal) {
  if (shuttingDown) return;
  shuttingDown = true;
  log.info(`${signal} received, shutting down`);
  await stopSession('bot shutting down').catch((err) => log.error(err.message));
  transcriber.stop();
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
