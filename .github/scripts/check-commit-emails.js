#!/usr/bin/env node
/**
 * No real email address in git metadata. Ever.
 *
 * "Nothing but code and how-to" includes commit metadata, which is easy to
 * forget precisely because it never appears in a file. This repository's
 * history was rewritten once already to remove a personal address that got in
 * that way; this guard exists because the thing that failed the first time was
 * somebody remembering.
 *
 * Usage:
 *   check-commit-emails.js <range>       check a commit range as new work: every rule, every commit
 *   check-commit-emails.js --all         check every ref, each commit under the rules of its date
 *   check-commit-emails.js --self-test   prove the check can actually fail
 *   check-commit-emails.js --title <title> [<branch>]
 *                                        check a pull request's title and head branch, which a
 *                                        merge puts on main
 */
import { execFileSync, spawn, spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { scanText } from './check-no-real-data.js';

/**
 * Addresses allowed to appear.
 *
 * Deliberately an allow-list of shapes, not a deny-list of known-bad addresses.
 * A deny-list only ever catches the leak you have already had.
 */
const ALLOWED = [
  /^\d+\+[A-Za-z0-9-]+@users\.noreply\.github\.com$/, // GitHub per-account masked address
  /^[A-Za-z0-9-]+@users\.noreply\.github\.com$/, // older GitHub masked form
  /^noreply@github\.com$/, // GitHub's own web-UI commits and merges
];

/**
 * Before this instant (committer date), a commit could carry a service's no-reply address as its
 * author, committer or co-author. Pushed history is never rewritten, so those commits keep it. A
 * commit made from this instant on may carry only the shapes above.
 *
 * Dates count in the whole history only (--all). A range is new work on its way in, and every rule
 * applies to every commit in it, whatever its date (`everyCommit`): a squash merge copies the
 * messages of a pull request's commits, and their co-authors, into one new commit dated at the
 * merge, which the whole history then holds for good.
 */
const EARLIER_RULE_UNTIL = Date.parse('2026-12-31T00:00:00Z');
const SERVICE_NOREPLY = /^noreply@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$/;

const committedFrom = (commit, instant, everyCommit) =>
  everyCommit || Date.parse(commit.committed) >= instant;
const isAllowed = (email, commit, everyCommit) =>
  ALLOWED.some((re) => re.test(email)) ||
  (!committedFrom(commit, EARLIER_RULE_UNTIL, everyCommit) && SERVICE_NOREPLY.test(email));
const git = (args, cwd) => execFileSync('git', args, { cwd, encoding: 'utf8' });

// ---------------------------------------------------------------------------
// Reading the history.
// ---------------------------------------------------------------------------

/**
 * Every commit is read in one pass, as these fields. git ends each field with a NUL (`-z` ends the
 * last one), and no commit message can hold a NUL (git refuses one), so no message can move a
 * field, whatever other control characters it holds.
 */
const FIELDS = ['sha', 'authorName', 'authorEmail', 'committerName', 'committerEmail', 'committed',
  'subject', 'trailers', 'body'];
const FORMAT = '%H%x00%an%x00%ae%x00%cn%x00%ce%x00%cI%x00%s%x00%(trailers:only,unfold)%x00%B';
const SHA = /^[0-9a-f]{40}(?:[0-9a-f]{24})?$/;

/**
 * What git prints, one field at a time as it comes. A whole history is more than any buffer would
 * hold (`execFileSync` stops at 1 MiB, Node's default), so nothing is held but the field being read.
 * A git that fails or is stopped throws: a read that broke is never a clean history.
 */
async function* gitFields(args, cwd) {
  const child = spawn('git', args, { cwd, stdio: ['ignore', 'pipe', 'inherit'] });
  const ended = new Promise((resolve, reject) => {
    child.on('error', reject);
    child.on('close', (code, signal) => {
      if (code === 0) resolve();
      else reject(new Error(`git ${args[0]} ended with ${signal ?? `exit code ${code}`}`));
    });
  });
  ended.catch(() => {}); // awaited below; this only keeps an early failure from going unhandled
  child.stdout.setEncoding('utf8');
  let rest = '';
  for await (const piece of child.stdout) {
    const fields = (rest + piece).split('\0');
    rest = fields.pop();
    yield* fields;
  }
  await ended;
  if (rest) throw new Error('git output ended inside a field');
}

/** The fields as commits. Anything that does not read as one stops the read. */
async function* commitsOf(fields) {
  let row = [];
  for await (const field of fields) {
    row.push(field);
    if (row.length < FIELDS.length) continue;
    const commit = Object.fromEntries(FIELDS.map((name, i) => [name, row[i]]));
    if (!SHA.test(commit.sha) || Number.isNaN(Date.parse(commit.committed))) {
      throw new Error(`git output does not read as commits (at "${commit.sha.slice(0, 40)}")`);
    }
    yield commit;
    row = [];
  }
  if (row.length) throw new Error('git output ended inside a commit');
}

/** The commits read, counted against git's own count: a read that lost or gained one stops. */
async function* countedAs(expected, read) {
  let count = 0;
  for await (const commit of read) {
    count += 1;
    yield commit;
  }
  if (count !== expected) throw new Error(`read ${count} commits where git counts ${expected}`);
}

/** Every commit in the range (every ref with none), as `read` turns git's fields into commits. */
async function* commits(range, cwd, read = commitsOf) {
  const target = range ? [range] : ['--all'];
  const expected = Number(git(['rev-list', '--count', ...target], cwd).trim());
  yield* countedAs(expected, read(gitFields(['log', '-z', `--format=${FORMAT}`, ...target], cwd)));
}

// ---------------------------------------------------------------------------
// The rules, one commit at a time.
// ---------------------------------------------------------------------------

function addressProblems(commit, everyCommit) {
  return [
    ['author', commit.authorEmail],
    ['committer', commit.committerEmail],
  ]
    .filter(([, email]) => !isAllowed(email, commit, everyCommit))
    .map(([role, email]) => ({ sha: commit.sha, role, email, subject: commit.subject }));
}

/**
 * Trailers carry addresses too (Co-authored-by, Signed-off-by, Reviewed-by and the rest), and those
 * get pasted in by hand. Every address in the message's trailers, as git itself reads them, is
 * checked, and so is a Co-authored-by line anywhere in the message.
 */
const ADDRESS = /[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+/g;
const KEY = /^\s*([A-Za-z][A-Za-z0-9-]*)\s*:/;
const trailerLines = (trailers, body) => [
  ...trailers.split('\n').filter((line) => KEY.test(line)),
  ...body.split('\n').filter((line) => /^\s*co-authored-by\s*:/i.test(line)),
];

function trailerProblems(commit, everyCommit) {
  const problems = [];
  for (const line of new Set(trailerLines(commit.trailers, commit.body))) {
    const key = line.match(KEY)[1].toLowerCase();
    for (const match of line.matchAll(ADDRESS)) {
      if (!isAllowed(match[0], commit, everyCommit)) {
        problems.push({ sha: commit.sha, role: `${key} trailer`, email: match[0], subject: '' });
      }
    }
  }
  return problems;
}

/**
 * From EARLIER_RULE_UNTIL on, a commit's message holds only the addresses this repository allows in
 * its files: the message is read by check-no-real-data.js's own rule (scanText), so the two cannot
 * differ. A picture's size in its file name (an @2x, @1.5x or @2x-dark before .png) is not an address.
 */
const PICTURE_SIZE = /@\d+(?:\.\d+)?x(?:-[A-Za-z0-9-]+)?\.(?:png|jpe?g|gif|webp|svg|avif|heic|ico|bmp|tiff?)$/i;

const addressesIn = (text) => [
  ...new Set(
    scanText('message', text)
      .map(({ value }) => value)
      .filter((value) => !PICTURE_SIZE.test(value)),
  ),
];

function messageProblems(commit, everyCommit) {
  if (!committedFrom(commit, EARLIER_RULE_UNTIL, everyCommit)) return [];
  return addressesIn(commit.body).map((email) => ({ sha: commit.sha, role: 'message', email, subject: commit.subject }));
}

/**
 * From EARLIER_RULE_UNTIL on, a commit names no AI company or product in its message or in its
 * author's or committer's name. The names are held as sha256 digests, so that this file never
 * spells them out (as check-no-real-data.js holds real addresses):
 *   NAMED                 the lowercased word, in any case;
 *   NAMED_AS_WRITTEN      a name that is also a plain word (a verb, a book, a noun), only as written;
 *   NAMED_JOINED          a name written as two words, joined by a space, hyphen or underscore;
 *   NAMED_BEFORE_NUMBER   a name that is also a plain word, only before a model number: joined
 *                         (Name3, name-3, name_3) in any case, after a space only capitalized.
 * Words are read as letters, by their camel-case parts (OpenThingClient: Open, Thing, Client, and
 * every run of them) and by every run of capitals in full (THINGs: THING), so that a version number,
 * a plural or a code name around a name does not hide it.
 */
const NAMED = new Set([
  '053ea4804ef1bb33d4a3d6fb024a614b6d257cebc2bc7cd915da9c9522f37ffc',
  '3ea125d0bff386e6754b3782b300016fc79a9cf8f8669c0a5c3db64467ddb681',
  '5d72436256ada53828b51895a94bb8489e9f1ac4fe937a8024ef1594e7045ff6',
  '60965168ce762e949600281ba6d01fee136e5b6e8257b1f216f9025ed324474c',
  '67f2d22514622d1be30c14ee9f3cb104503a159a33a656ca91a1953aa9616429',
  '6f7ac1823da81d2e52d1a1549ee69c85bbf8bb56d06682849e7c09da2785ce3b',
  '76e3c7bfe641ea125c0c2e1c5f89349e17b352ed128d528de2443794e7acf870',
  '7d3194f79e645c42e4396dda38be04766810ec6a00d00aced3ffc2a0a1f1a9ef',
  '920510199770f4d65cb8aaa2cd12bdb2b8c37f5b3907c50a734a0e3409da2823',
  'c70eca6b0f88f44d81a41311647e50fda1ac454ec04ffd442b0eb4743a993131',
  'c857d09db23e6822e3600bc06ad8d58f92ed62bc8efd81c753f77048662cb97d',
  'd203a277f19a8f7d78fe8e9a621534b2cbd8ef1f0d809908ffc481e778858872',
  'd931372ba7f836a0bf8405601b0a293927ba20bf368f12b2cf3affc384c8a9da',
]);
const NAMED_AS_WRITTEN = new Set([
  '616efbe96852d8c957d6be5634ed41e871cf1ecf134c9b9693f614daeb15137c',
  'daeed48c26239eefa88416ecb43801d6479a0919015fadd6e33f9956739ec716',
  'dca61d32363b091bf130e0b539eaa6557a3a035be17a1be1e3dc2c183eafcd2f',
  'e39780fa8ea72413d463da666417679b0989b729053f7572c22e0036724ac576',
  'f394cc2a6da7dfd6794ead5665c4d131306e969c6f969580bf5235442b69d022',
  'fe9a8450aa01a07be12f329e73d17ffa5fbfcc6815d3851b8011c1cb427b4038',
]);
const NAMED_JOINED = new Set([
  'd203a277f19a8f7d78fe8e9a621534b2cbd8ef1f0d809908ffc481e778858872',
]);
const NAMED_BEFORE_NUMBER = new Set([
  '3fb22a5597fb91ee4f9abbf30ea69d318be150e0fcf3ca1db8ca334b520d2894',
  'fc5a1047f5919892fcdf8aa79ea5d6bb6531b5c176939ef0110906cb225941c1',
]);
const HELD = { anyCase: NAMED, asWritten: NAMED_AS_WRITTEN, joined: NAMED_JOINED, beforeNumber: NAMED_BEFORE_NUMBER };

const hashOf = (text) => createHash('sha256').update(text).digest('hex');
const digestOf = (word) => hashOf(word.toLowerCase());
const partsOf = (word) => word.match(/[A-Z]+(?![a-z])|[A-Z]?[a-z]+/g) || [];

function* runsOf(word) {
  const parts = partsOf(word);
  for (let i = 0; i < parts.length; i += 1) {
    for (let j = i + 1; j <= parts.length; j += 1) yield parts.slice(i, j).join('');
  }
}

function namesIn(text, names = HELD) {
  for (const word of text.match(/[A-Za-z]+/g) || []) {
    for (const run of [...runsOf(word), ...(word.match(/[A-Z]{2,}/g) || [])]) {
      if (names.anyCase.has(digestOf(run)) || names.asWritten.has(hashOf(run))) return true;
    }
  }
  for (const [, first, second] of text.matchAll(/(?<![A-Za-z])(?=([A-Za-z]+)[ _-]([A-Za-z]+))/g)) {
    if (names.joined.has(digestOf(first + second))) return true;
  }
  for (const [, word, gap] of text.matchAll(/([A-Za-z]+)([ _-]?)\d/g)) {
    const name = partsOf(word).pop() || word;
    if (names.beforeNumber.has(digestOf(name)) && (gap !== ' ' || /^[A-Z]/.test(name))) return true;
  }
  return false;
}

function nameProblems(commit, names = HELD, everyCommit = false) {
  if (!committedFrom(commit, EARLIER_RULE_UNTIL, everyCommit)) return [];
  return [
    ['message', commit.body],
    ['author name', commit.authorName],
    ['committer name', commit.committerName],
  ]
    .filter(([, text]) => namesIn(text, names))
    .map(([where]) => ({ sha: commit.sha, where, subject: commit.subject }));
}

/**
 * Every rule over every commit in the range, in one read of the history. With `everyCommit`, every
 * rule applies to every commit, whatever its date.
 */
async function findings(range, cwd, names = HELD, everyCommit = false) {
  const found = { addresses: [], trailers: [], message: [], names: [] };
  for await (const commit of commits(range, cwd)) {
    found.addresses.push(...addressProblems(commit, everyCommit));
    found.trailers.push(...trailerProblems(commit, everyCommit));
    found.message.push(...messageProblems(commit, everyCommit));
    found.names.push(...nameProblems(commit, names, everyCommit));
  }
  return found;
}

// ---------------------------------------------------------------------------
// Reports.
// ---------------------------------------------------------------------------

function report(problems, say) {
  if (problems.length === 0) return true;
  say.error('\nUNMASKED EMAIL ADDRESS IN GIT METADATA\n');
  for (const p of problems) {
    say.error(`  ${p.sha.slice(0, 10)}  ${p.role.padEnd(18)} ${p.email}`);
    if (p.subject) say.error(`              ${p.subject}`);
  }
  say.error(
    '\nSet your commit identity to the masked address before committing:\n' +
      '\n  git config user.email "<id>+<login>@users.noreply.github.com"\n' +
      '\nand turn on Settings -> Emails -> "Keep my email address private" on\n' +
      "GitHub, or its web UI stamps your real address onto every squash merge.\n" +
      "\nIn a pull request's commits, and in any commit from " +
      new Date(EARLIER_RULE_UNTIL).toISOString() +
      ' on, write a made-up address (example.com) instead of a real one.\n',
  );
  return false;
}

function reportNames(problems, say) {
  if (problems.length === 0) return true;
  say.error('\nAN AI COMPANY OR PRODUCT NAMED IN A NEW COMMIT\n');
  for (const p of problems) say.error(`  ${p.sha.slice(0, 10)}  ${p.where.padEnd(15)} ${p.subject}`);
  say.error(
    "\nA pull request's commits, and every commit from " +
      new Date(EARLIER_RULE_UNTIL).toISOString() +
      ' on, name no AI company or product, in the message or as author or committer.' +
      ' Amend or reword the commit before pushing it.\n',
  );
  return false;
}

/** A range is new work: every rule over every commit in it. With none, the whole history by date. */
async function main(range, cwd, names = HELD, say = console) {
  const found = await findings(range, cwd, names, Boolean(range));
  const clean = [
    report([...found.addresses, ...found.trailers, ...found.message], say),
    reportNames(found.names, say),
  ].every(Boolean);
  if (clean) say.log(`commit metadata clean${range ? ` for ${range}` : ' across all refs'}.`);
  return clean;
}

/**
 * Git's location variables (GIT_DIR and its kin) point every git call at one repository, whatever
 * folder it runs in. The scratch repositories of the title check and the self-test are found by
 * their folder alone, so these are dropped first: a GIT_DIR exported by a hook or a --git-dir run
 * cannot send the scratch commits, or the reads that follow them, into a real repository.
 */
const GIT_LOCATION = ['GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE', 'GIT_OBJECT_DIRECTORY',
  'GIT_ALTERNATE_OBJECT_DIRECTORIES', 'GIT_COMMON_DIR'];
const forgetGitLocation = () => {
  for (const key of GIT_LOCATION) delete process.env[key];
};

/**
 * A pull request's title and its head branch land on main in one of two commits: a squash merge,
 * whose subject is the title, and a merge commit, "Merge pull request #N from owner/branch" with the
 * title as its body, where a title shaped like "Area: text" is read as a trailer. Both commits are
 * made in a scratch repository and read like the commits of a range: every rule, whatever the date.
 */
const landings = (title, branch) => [
  ['squash merge', title],
  ...(branch === undefined ? [] : [['merge commit', `Merge pull request #0 from ${branch.replace(':', '/')}\n\n${title}`]]),
];
// Dated long before every cutoff, so the rules hold only because the commits are read as new work.
const LANDED_AT = '2000-01-01T00:00:00Z';
const LANDED_BY = { name: 'Merge', email: '1234+control@users.noreply.github.com' };

async function checkTitle(texts, names = HELD, say = console) {
  if (texts.length === 0 || texts.length > 2) {
    throw new Error('--title takes the pull request title and, after it, its head branch');
  }
  forgetGitLocation();
  const dir = mkdtempSync(path.join(tmpdir(), 'title-check-'));
  try {
    git(['init', '-q', '-b', 'main'], dir);
    const landed = new Map();
    for (const [label, message] of landings(...texts)) {
      execFileSync(
        'git',
        ['-c', 'commit.gpgsign=false', '-c', 'core.hooksPath=/dev/null', 'commit', '-q', '--allow-empty',
          '--allow-empty-message', '--cleanup=verbatim', '-F', '-'],
        {
          cwd: dir,
          input: message,
          env: {
            ...process.env,
            GIT_AUTHOR_NAME: LANDED_BY.name,
            GIT_COMMITTER_NAME: LANDED_BY.name,
            GIT_AUTHOR_EMAIL: LANDED_BY.email,
            GIT_COMMITTER_EMAIL: LANDED_BY.email,
            GIT_AUTHOR_DATE: LANDED_AT,
            GIT_COMMITTER_DATE: LANDED_AT,
          },
        },
      );
      landed.set(git(['rev-parse', 'HEAD'], dir).trim(), label);
    }
    const problems = Object.values(await findings(null, dir, names, true)).flat();
    if (problems.length === 0) {
      say.log(`pull request ${texts.length === 2 ? 'title and branch' : 'title'} clean.`);
      return true;
    }
    say.error('\nA PULL REQUEST TITLE OR BRANCH THAT WOULD LAND ON MAIN\n');
    for (const p of problems) {
      say.error(`  ${landed.get(p.sha).padEnd(13)} ${p.role ?? p.where}${p.email ? ` ${p.email}` : ''}`);
    }
    say.error(
      "\nA squash merge makes a pull request's title the commit's subject, and a merge commit names" +
        ' its branch and carries the title, so both land on main and pass every rule a new commit does.' +
        ' Retitle the pull request, or push the work to a new branch.\n',
    );
    return false;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

// ---------------------------------------------------------------------------
// The control. A guard nobody has watched fail is not known to work.
// ---------------------------------------------------------------------------
async function selfTest() {
  forgetGitLocation();
  const dir = mkdtempSync(path.join(tmpdir(), 'email-guard-'));
  const fail = (why) => {
    console.error(`SELF-TEST FAILED: ${why}`);
    return false;
  };
  try {
    git(['init', '-q', '-b', 'main'], dir);
    const before = '2026-12-20T12:00:00Z';
    const after = '2027-01-02T12:00:00Z';
    const masked = '1234+control@users.noreply.github.com';
    // The rules read the committer date: each plant's author date is on the other side of the
    // cutoff, so a check that read the author date instead would fail every plant.
    const commitBy = (iso, email, message, who = {}, where = dir) =>
      execFileSync('git', ['-c', `user.email=${email}`, '-c', 'core.hooksPath=/dev/null', 'commit', '-q', '--allow-empty', '-m', message], {
        cwd: where,
        env: {
          ...process.env,
          // Set here, so a hook's own identity in the environment cannot stand in for the plant's.
          GIT_AUTHOR_EMAIL: email,
          GIT_COMMITTER_EMAIL: email,
          GIT_COMMITTER_DATE: iso,
          GIT_AUTHOR_DATE: iso === before ? after : before,
          GIT_AUTHOR_NAME: who.author ?? 'Control',
          GIT_COMMITTER_NAME: who.committer ?? 'Control',
        },
      });
    const last = (where = dir) => `${git(['rev-parse', 'HEAD'], where).trim()}^!`;
    const found = (names = HELD, everyCommit = false) => findings(last(), dir, names, everyCommit);

    // Author and committer addresses, and the earlier rule for a service's no-reply address.
    commitBy(before, masked, 'masked');
    if ((await found()).addresses.length !== 0) return fail('a properly masked commit was rejected');
    commitBy(before, 'someone@example.com', 'planted real address');
    if ((await found()).addresses.length === 0) return fail('a commit with a real address was NOT caught');
    commitBy(before, 'noreply@example.com', 'old');
    if ((await found()).addresses.length !== 0) return fail('a no-reply author before the cutoff was refused');
    commitBy(after, 'noreply@example.com', 'new');
    if ((await found()).addresses.length === 0) return fail('a no-reply author after the cutoff was NOT caught');

    // Trailers, as git reads them, and a Co-authored-by line anywhere.
    const trailerCases = [
      [before, 'old\n\nCo-authored-by: A <real.person@example.org>', true, 'a real address in a co-author trailer'],
      [before, 'old\n\nCo-authored-by: A <noreply@example.com>', false, 'a no-reply co-author before the cutoff'],
      [after, 'new\n\nCo-authored-by: A <noreply@example.com>', true, 'a no-reply co-author after the cutoff'],
      [after, 'new\n\nSigned-off-by: A <real.person@example.org>', true, 'a real address in a Signed-off-by trailer'],
      [before, 'old\n\nReviewed-by: A <noreply@example.com>', false, 'a no-reply reviewer before the cutoff'],
      [before, 'old\n\nCo-authored-by: A <real.person@example.org>\n\nA paragraph after it: git reads no trailer.',
        true, 'a Co-authored-by line outside the trailers'],
      [after, 'new\n\nlower-case: an owner kept as a@example.com is one address.\n\nok', false,
        'a sentence shaped like a trailer'],
    ];
    for (const [iso, message, caught, what] of trailerCases) {
      commitBy(iso, masked, message);
      if (((await found()).trailers.length !== 0) !== caught) return fail(`${what} was ${caught ? 'NOT caught' : 'refused'}`);
    }

    // Any address in a new message. Built here, so that no file holds a real-looking address.
    const realLooking = ['someone.real', 'a-real-company.example-not'].join('@');
    const pictures = ['2x.png', '2x-dark.png', '1.5x.png', '3x.webp'].map((size) => ['logo', size].join('@')).join(', ');
    const messageCases = [
      [after, `new\n\nWrite to ${realLooking} about it.`, true, 'a real address in a new message'],
      [before, `old\n\nWrite to ${realLooking} about it.`, false, 'an address in a message before the cutoff'],
      [after, `new\n\nWrite to a@example.org, b@example.net or ${masked}; pin pkg@1.2.3, react@18.x.`, false,
        'a made-up or masked address, or a version, in a new message'],
      [after, `new\n\nThe pictures ${pictures}.`, false, "a picture's size in a new message"],
      [after, `new\n\nWrite to ${['someone', '2x.com'].join('@')}.`, true, 'an address at a domain shaped like a size'],
      [after, `new\n\nWrite to ${['someone', '2x.png.real-company.com'].join('@')}.`, true,
        'an address whose domain only begins like a picture'],
    ];
    for (const [iso, message, caught, what] of messageCases) {
      commitBy(iso, masked, message);
      if (((await found()).message.length !== 0) !== caught) return fail(`${what} was ${caught ? 'NOT caught' : 'refused'}`);
    }
    // A message is refused exactly where this repository's files are.
    for (const address of [realLooking, 'a@example.org', masked, ['owner', 'example.invalid'].join('@'),
      ['desk', 'garage.test'].join('@'), ['git', 'github.com'].join('@')]) {
      commitBy(after, masked, `new\n\nWrite to ${address}.`);
      if (((await found()).message.length !== 0) !== (scanText('control', address).length !== 0)) {
        return fail(`a message and a file disagree on ${address}`);
      }
    }

    // Names, through digests made here for made-up names.
    const madeUp = {
      anyCase: new Set([digestOf('examplebot')]),
      asWritten: new Set([hashOf('Examplename')]),
      joined: new Set([digestOf('examplepair')]),
      beforeNumber: new Set([digestOf('examplemodel')]),
    };
    const nameCases = [
      [after, 'Written with Examplebot2.5.', {}, true, 'a name in a new message'],
      [after, 'An ExamplebotClient call.', {}, true, 'a name as a camel-case part'],
      [after, 'Two EXAMPLEBOTs.', {}, true, 'a name in capitals before a plural'],
      [before, 'Written with Examplebot.', {}, false, 'a name before the cutoff'],
      [after, 'A plain message.', {}, false, 'a plain new message'],
      [after, 'Ask Examplename.', {}, true, 'a name held as written'],
      [after, 'an examplename, the plain word.', {}, false, 'a plain word held as written'],
      [after, 'From the Example Pair hub and the example_pair one.', {}, true, 'a name in two words'],
      [after, 'An example, then a pair.', {}, false, 'two words apart'],
      [after, 'Examplemodel 3 runs here.', {}, true, 'a capitalized name before a number'],
      [after, 'An examplemodel-2 file.', {}, true, 'a name joined to a number'],
      [after, 'It examplemodel 3 times.', {}, false, 'a plain word before a number'],
      [after, 'plain', { author: 'Examplebot' }, true, 'a name as the author'],
      [after, 'plain', { committer: 'Examplebot' }, true, 'a name as the committer'],
      [before, 'plain', { author: 'Examplebot', committer: 'Examplebot' }, false, 'a name as the author before the cutoff'],
      // Control characters an older reader split on are only text: the name after them is read.
      [after, `new\x1e${'0'.repeat(40)}\x1f${before}\x1fWritten with Examplebot.`, {}, true,
        'a name after control characters'],
    ];
    for (const [iso, message, who, caught, what] of nameCases) {
      commitBy(iso, masked, message, who);
      if (((await found(madeUp)).names.length !== 0) !== caught) return fail(`${what} was ${caught ? 'NOT caught' : 'refused'}`);
    }
    const digests = [...NAMED, ...NAMED_AS_WRITTEN, ...NAMED_JOINED, ...NAMED_BEFORE_NUMBER];
    if (NAMED.size !== 13 || NAMED_AS_WRITTEN.size !== 6 || NAMED_JOINED.size !== 1 ||
      NAMED_BEFORE_NUMBER.size !== 2 || !digests.every((d) => /^[0-9a-f]{64}$/.test(d))) {
      return fail('the names are not the sha256 digests counted here');
    }

    // A range is new work: every rule applies to every commit in it, whatever its date.
    const oldWork = [
      [masked, 'old\n\nWritten with Examplebot.', 'names', 'a name in a message'],
      [masked, `old\n\nWrite to ${realLooking}.`, 'message', 'an address in a message'],
      [masked, 'old\n\nCo-authored-by: A <noreply@example.com>', 'trailers', 'a no-reply co-author'],
      ['noreply@example.com', 'old', 'addresses', 'a no-reply author'],
    ];
    for (const [email, message, rule, what] of oldWork) {
      commitBy(before, email, message);
      if ((await found(madeUp))[rule].length !== 0) return fail(`${what} before the cutoff was refused by date`);
      if ((await found(madeUp, true))[rule].length === 0) return fail(`${what} before the cutoff was NOT caught in a range`);
    }

    // A read that does not match git's own count stops.
    async function* oneRecord() {
      yield* ['a'.repeat(40), 'Control', masked, 'Control', masked, before, 'plain', '', 'plain'];
    }
    const countStops = async (expected) => {
      try {
        let read = 0;
        for await (const commit of countedAs(expected, commitsOf(oneRecord()))) read += commit ? 1 : 0;
        return read !== 1;
      } catch {
        return true;
      }
    };
    if (!(await countStops(2)) || !(await countStops(0)) || (await countStops(1))) {
      return fail("a read that does not match git's count was not stopped");
    }
    // ...and the history's own read is counted: a reader that loses a commit is stopped.
    async function* losesOne(fields) {
      let skipped = false;
      for await (const commit of commitsOf(fields)) {
        if (skipped) yield commit;
        skipped = true;
      }
    }
    const readStops = async (read) => {
      try {
        for await (const commit of commits(last(), dir, read)) if (!commit) return false;
        return false;
      } catch {
        return true;
      }
    };
    if (!(await readStops(losesOne)) || (await readStops(commitsOf))) {
      return fail('a history read that lost a commit was not stopped');
    }

    // A record that does not read as a commit stops the read.
    async function* misread() {
      yield* ['not a commit', ...FIELDS.slice(1).map(() => '')];
    }
    const stopped = await (async () => {
      try {
        for await (const commit of commitsOf(misread())) if (commit) return false;
        return false;
      } catch {
        return true;
      }
    })();
    if (!stopped) return fail('a record that does not read as a commit was accepted');

    // The run itself: what it says and how it ends.
    const quiet = { log() {}, error() {} };
    commitBy(after, masked, 'new\n\nWritten with Examplebot.');
    if ((await main(last(), dir, madeUp, quiet)) !== false) return fail('the run let a name in a new message through');
    commitBy(after, masked, `new\n\nWrite to ${realLooking}.`);
    if ((await main(last(), dir, madeUp, quiet)) !== false) return fail('the run let an address in a new message through');
    commitBy(after, masked, 'new\n\nA plain message.');
    if ((await main(last(), dir, madeUp, quiet)) !== true) return fail('the run refused a plain new commit');
    if ((await main(null, dir, madeUp, quiet)) !== false) return fail('the run over every planted commit was clean');
    // The run over a range checks every commit as new work; the run over the whole history, by date.
    const history = mkdtempSync(path.join(dir, 'history-'));
    git(['init', '-q', '-b', 'main'], history);
    commitBy(before, masked, 'old\n\nWritten with Examplebot.', {}, history);
    if ((await main(null, history, madeUp, quiet)) !== true) return fail('the whole history refused a name by date');
    if ((await main(last(history), history, madeUp, quiet)) !== false) {
      return fail('the run over a range let a name before the cutoff through');
    }

    // A pull request's title and branch: the message rules, as new work.
    const titleCases = [
      [['Fix the gate', 'org:checks/fix-the-gate'], true, 'a plain title and branch'],
      [['Written with Examplebot'], false, 'a name in a title'],
      [['Fix the gate', 'org:examplebot/fix-the-gate'], false, 'a name in a branch'],
      [['An ExamplebotClient fix'], false, 'a name as a camel-case part of a title'],
      [[`Write to ${realLooking}`], false, 'a real address in a title'],
      [['Fix the gate', `org:checks/${realLooking}`], false, 'a real address in a branch'],
      [[`Resize ${['logo', '2x.png'].join('@')}`, `org:checks/${['logo', '2x.png'].join('@')}`], true,
        "a picture's size in a title and branch"],
      [[`Thanks ${masked}`], true, 'a masked address in a title'],
      // A merge commit reads "Docs: ..." as a trailer, where only a masked address may stand.
      [[`Docs: write to ${['owner', 'example.com'].join('@')}`], true, 'an invented address in a squashed title'],
      [[`Docs: write to ${['owner', 'example.com'].join('@')}`, 'org:checks/docs'], false,
        'an invented address in a title a merge commit reads as a trailer'],
      [[`#${realLooking}`], false, 'a real address in a title that starts with #'],
      [['', 'org:checks/x'], true, 'an empty title'],
    ];
    for (const [texts, clean, what] of titleCases) {
      if ((await checkTitle(texts, madeUp, quiet)) !== clean) {
        return fail(`${what} was ${clean ? 'refused' : 'NOT caught'}`);
      }
    }
    for (const texts of [[], ['a', 'b', 'c']]) {
      let stopped = false;
      try {
        await checkTitle(texts, madeUp, quiet);
      } catch {
        stopped = true;
      }
      if (!stopped) return fail(`a title check of ${texts.length} parts was run`);
    }
    // A git setting cannot change what is read: with commit.cleanup=strip, a line starting # still counts.
    const setting = { GIT_CONFIG_COUNT: '1', GIT_CONFIG_KEY_0: 'commit.cleanup', GIT_CONFIG_VALUE_0: 'strip' };
    const saved = Object.fromEntries(Object.keys(setting).map((key) => [key, process.env[key]]));
    Object.assign(process.env, setting);
    try {
      if ((await checkTitle([`#${realLooking}`], madeUp, quiet)) !== false) return fail('a git setting hid a line of a title');
    } finally {
      for (const [key, value] of Object.entries(saved)) {
        if (value === undefined) delete process.env[key];
        else process.env[key] = value;
      }
    }
    // A GIT_DIR in the environment cannot send the scratch commits into another repository: not in a
    // run, not from the command line, and not in the self-test itself, which runs itself once with
    // GIT_DIR on the decoy (a marker keeps that run from doing the same).
    const decoy = mkdtempSync(path.join(dir, 'decoy-'));
    git(['init', '-q', '-b', 'main'], decoy);
    const onDecoy = { ...process.env, GIT_DIR: path.join(decoy, '.git') };
    process.env.GIT_DIR = onDecoy.GIT_DIR;
    try {
      await checkTitle(['Fix the gate', 'org:checks/fix'], madeUp, quiet);
    } finally {
      delete process.env.GIT_DIR;
    }
    const self = (args, env) =>
      spawnSync(process.execPath, [fileURLToPath(import.meta.url), ...args], { env, encoding: 'utf8' }).status;
    if (self(['--title', 'Fix the gate', 'org:checks/fix'], onDecoy) !== 0) {
      return fail('the command line refused a plain title with a GIT_DIR in the environment');
    }
    if (!process.env.EMAIL_GUARD_INNER_RUN && self(['--self-test'], { ...onDecoy, EMAIL_GUARD_INNER_RUN: '1' }) !== 0) {
      return fail('the self-test failed with a GIT_DIR in the environment');
    }
    if (git(['rev-list', '--all', '--count'], decoy).trim() !== '0') {
      return fail('a GIT_DIR in the environment took the scratch commits');
    }
    // The command line runs the title check and its exit says the result. It reads this file's own
    // names, which the file never spells out, so its plants are addresses.
    const exitOf = (args) =>
      spawnSync(process.execPath, [fileURLToPath(import.meta.url), ...args], { encoding: 'utf8' }).status;
    const commandCases = [
      [['--title', 'Fix the gate', 'org:checks/fix-the-gate'], 0, 'a plain title and branch'],
      [['--title', `Write to ${realLooking}`], 1, 'a real address in a title'],
      [['--title', 'Fix the gate', `org:checks/${realLooking}`], 1, 'a real address in a branch'],
      [['--title'], 1, 'no title'],
      [['--title', 'a', 'b', 'c'], 1, 'three parts'],
    ];
    for (const [args, code, what] of commandCases) {
      if (exitOf(args) !== code) return fail(`the command line with ${what} did not exit ${code}`);
    }

    console.log('self-test OK — masked passes; a real address in author metadata fails;');
    console.log('               a no-reply address passes only on a commit before the cutoff;');
    console.log('               every trailer address is checked, and a Co-authored-by line anywhere;');
    console.log('               a new message holds no real address and, with its author and');
    console.log('               committer, names no AI; a message cannot move what is read;');
    console.log('               a range is new work: every rule on every commit, whatever its date;');
    console.log("               a read that does not match git's count stops;");
    console.log("               a pull request's title and branch hold no real address and name no AI;");
    console.log('               a GIT_DIR in the environment cannot reach the scratch repositories.');
    return true;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

// ---------------------------------------------------------------------------

const [arg, ...rest] = process.argv.slice(2);
const run =
  arg === '--self-test'
    ? selfTest()
    : arg === '--title'
      ? checkTitle(rest)
      : main(arg && arg !== '--all' ? arg : null, process.cwd());
run.then(
  (ok) => process.exit(ok ? 0 : 1),
  (error) => {
    console.error(`check-commit-emails: ${error.message}`);
    process.exit(1);
  },
);
