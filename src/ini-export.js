// Prints the settings in cuckoo.ini as shell `export` lines, for
// docker-entrypoint.sh to eval, so its checks see the same settings the bot
// does. Variables already in the environment (e.g. docker run -e) win, as
// they do in the bot.
import { readSettings } from './cuckoo-ini.js';

try {
  for (const [env, value] of Object.entries(readSettings(process.argv[2]))) {
    if (env in process.env) continue;
    console.log(`export ${env}='${value.replaceAll("'", "'\\''")}'`);
  }
} catch (err) {
  console.error(err.message);
  process.exit(1);
}
