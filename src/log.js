function stamp() {
  return new Date().toISOString().replace('T', ' ').slice(0, 19);
}

export const log = {
  info: (...args) => console.log(stamp(), '[info]', ...args),
  warn: (...args) => console.warn(stamp(), '[warn]', ...args),
  error: (...args) => console.error(stamp(), '[error]', ...args),
};
