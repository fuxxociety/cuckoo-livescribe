// Who may do what. Worked out fresh on every command, button, form and
// reaction: an interaction's custom id only says which campaign or person it
// is about, never what the caller may do.
import { PermissionFlagsBits } from 'discord.js';

/** Admin of a server: Manage Server (Administrator implies it) or appointed. */
export function isAdmin(member, db) {
  if (!member) return false;
  return member.permissions.has(PermissionFlagsBits.ManageGuild) || db.isAppointedAdmin(member.guild.id, member.id);
}

/** The caller's role in one campaign: 'admin', 'dm', 'player' or 'viewer'. */
export function roleIn(member, campaign, db) {
  if (isAdmin(member, db)) return 'admin';
  if (campaign.dms.includes(member.id)) return 'dm';
  if (campaign.players.some((p) => p.userId === member.id)) return 'player';
  return 'viewer';
}

/** The DM or an admin: may change everything about the campaign. */
export function canManage(member, campaign, db) {
  const role = roleIn(member, campaign, db);
  return role === 'admin' || role === 'dm';
}

/** NPC names, the free prompt, others' personas and voices. */
export function canSeeAll(member, campaign, db) {
  return canManage(member, campaign, db);
}

/** A player, editing only their own character, personas and voices. Admins who play count too. */
export function isPlayer(member, campaign) {
  return campaign.players.some((p) => p.userId === member.id);
}

// What the bot itself needs in each channel.
export const VOICE_NEEDS = [
  [PermissionFlagsBits.ViewChannel, 'View Channel'],
  [PermissionFlagsBits.Connect, 'Connect'],
];
export const SCRIBE_NEEDS = [
  [PermissionFlagsBits.ViewChannel, 'View Channel'],
  [PermissionFlagsBits.SendMessages, 'Send Messages'],
  [PermissionFlagsBits.ReadMessageHistory, 'Read Message History'],
  [PermissionFlagsBits.CreatePublicThreads, 'Create Public Threads'],
  [PermissionFlagsBits.SendMessagesInThreads, 'Send Messages in Threads'],
  [PermissionFlagsBits.AddReactions, 'Add Reactions'], // the ✅ under a scribe-channel request
];
// View, Send, Read History, Add Reactions, Connect, Create Public Threads,
// Send in Threads, plus Manage Channels for creating scribe channels and
// Manage Messages for clearing 📝 reactions once an edit is done (optional:
// without it the reactions just stay).
export const INVITE_PERMISSIONS = '309238770768';
export const inviteUrl = (appId) =>
  `https://discord.com/oauth2/authorize?client_id=${appId}&scope=bot+applications.commands&permissions=${INVITE_PERMISSIONS}`;
// And the caller, so a DM can't point the bot at a channel they can't use.
export const CALLER_VOICE_NEEDS = VOICE_NEEDS;
export const CALLER_SCRIBE_NEEDS = [
  [PermissionFlagsBits.ViewChannel, 'View Channel'],
  [PermissionFlagsBits.SendMessages, 'Send Messages'],
];

/** The names of the permissions `who` (a member or the bot's member) lacks in `channel`. */
export function missing(channel, who, needs) {
  const perms = channel?.permissionsFor(who);
  if (!perms) return needs.map(([, name]) => name);
  return needs.filter(([flag]) => !perms.has(flag)).map(([, name]) => name);
}
