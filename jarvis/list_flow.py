"""The four list steps: gather, compare, write emails and save Fastmail drafts.

Each step is one message. It reads and writes CSV files in the drafts folder, so the next message can name the
result. Jarvis does the matching, fetching and saving; the model only fills in each step's arguments and, for
emails, writes one email per call.
"""

import json
from collections import Counter
from pathlib import PureWindowsPath

from pydantic import ValidationError

from . import artifacts, stop_hooks
from .cancellation import check_turn
from .config import JarvisError
from .ledger import ContactBlocked, Ledger, OutreachDraft, domain_key, email_key
from .lists import (compare, email_column, emails_file, list_name, name_column, read_table, site_domain, slug, valid_email,
                    write_table)
from .runtime import batch_limit, batch_limit_reached
from .steering import needs_new_turn
from .stop_hooks import OUTREACH_TOOLS, WRITTEN, draft_intent, list_key, row_draft
from .taint import preview
from .tool_io import utf8_bytes
from .tool_schema import ToolError
from .web_collect import COLUMNS as WEB_COLUMNS, Collector, email_type
from .web_route import public_queries

MAIL_COLUMNS = ("email", "name", "domain", "emails", "last_email")
EMAIL_COLUMNS = ("email", "organization", "subject", "body", "status")
# Rows shown when a save needs approval.
PREVIEW_ROWS = 20
# Retrying may succeed for these, so the row is left for the next request rather than marked.
RETRY_MESSAGES = ("did not finish", "invalid draft", "failed the", "evidence changed", "missing, repeated")


def stem(name):
    return PureWindowsPath(name).stem


def plural(count, word, many=None):
    return f"{count} {word if count == 1 else many or word + 's'}"


def limit_stop():
    """The error for a batch that has used up its time or tokens, or None."""
    reached = batch_limit_reached()
    return reached and ToolError("batch_limit", f"Stopped at the {reached} for writing emails in one request. Resume "
                                 "the run or ask again to write the rest.")


def left_out_note(reasons):
    """Say how many emails the outreach ledger blocked. reasons has one entry per email."""
    counts = ", ".join(f"{count} {reason}" for reason, count in Counter(reasons).items())
    return (f"{plural(len(reasons), 'email')} {'was' if len(reasons) == 1 else 'were'} left out because of the outreach "
            f"ledger: {counts}.")


class ListSteps:
    def __init__(self, flow):
        self.flow = flow

    @property
    def root(self):
        return self.flow.draft_root

    def run(self, attempt, name, args, cancel):
        step = {"list_gather": self.gather, "list_compare": self.compare,
                "list_write_emails": self.write_emails, "list_email_drafts": self.email_drafts}[name]
        if name not in OUTREACH_TOOLS:
            return step(attempt, args, cancel)
        try:
            receipt = step(attempt, args, cancel)
        except ToolError:
            self.stop_check(attempt, name, args)
            raise
        verdict = self.stop_check(attempt, name, args)
        if verdict is None or verdict.passed:
            return receipt
        return self.receipt(name, receipt.target, f"{receipt.message} Not complete: {verdict.detail}")

    def stop_check(self, attempt, name, args):
        """Match every row of the list to a validated draft and keep the result on the task."""
        try:
            return stop_hooks.check_outreach(self.root, self.flow.state, attempt.task["id"], args.file,
                                             saved=name == "list_email_drafts")
        except (ToolError, OSError):
            return None  # The list cannot be read, which the step itself has reported.

    def save(self, attempt, tool, name, header, rows, cancel, *, overwrite=False):
        """Save rows once the user agrees. Returns the file name and, when the user changed them, what to report."""
        shown = "\n".join(" | ".join(str(row.get(field, "")) for field in header) for row in rows[:PREVIEW_ROWS])
        artifact = artifacts.table(name, header, rows)
        changes = self.flow.confirm_write(
            attempt, tool, f"Save {plural(len(rows), 'row')} to {name}",
            " | ".join(header) + "\n" + preview(shown, 4000)
            + (f"\n[{len(rows) - PREVIEW_ROWS} more rows not shown]" if len(rows) > PREVIEW_ROWS else ""), cancel,
            content=json.dumps([header, rows], ensure_ascii=False), artifact=artifact)
        if changes:
            rows = artifacts.revise_rows(artifact, rows, changes)
        with self.flow.state.transaction("BEGIN IMMEDIATE") as db:
            self.flow.guard(db, attempt, writes=True)
        if overwrite:
            saved = write_table(self.root, name, header, rows, overwrite=True)
        else:
            # A resumed run that already saved its file must not save a second copy under another name.
            saved = attempt.run.memo("saved", lambda: write_table(self.root, name, header, rows))
        note = artifacts.change_note(artifact, changes)
        return saved, f"Saved {plural(len(rows), 'row')} to {saved}. {note}" if note else ""

    def receipt(self, tool, target, message):
        from .tool_flow import Receipt
        return Receipt("created", tool, target, summary=message, message=message)

    # Step 1: gather
    def gather(self, attempt, args, cancel):
        if args.save_as is not None:
            list_name(args.save_as)
        if args.source == "web":
            return self.gather_web(attempt, args, cancel)
        return self.gather_mail(attempt, args, cancel)

    def gather_web(self, attempt, args, cancel):
        if not args.query:
            raise ToolError("invalid_arguments", "Say what to find, such as 'donut shops in Leeds'.")
        query = public_queries([args.query])[0]
        self.flow.screen_queries([query])
        web = self.flow.web_search()
        if web.provider is None:
            raise ToolError("web_unavailable", "Web search is turned off, so Jarvis cannot find organisations.")
        rows, counts = attempt.run.memo("gathered", lambda: Collector(web).collect(query, args.limit, cancel))
        attempt.taint.mark("web")
        check_turn(cancel)
        if not rows:
            raise ToolError("no_results", f"The web search for '{query}' found no organisation websites.")
        saved, changed = self.save(attempt, "list_gather", args.save_as or slug(query) + ".csv", WEB_COLUMNS, rows,
                                   cancel)
        if changed:
            return self.receipt("list_gather", saved, changed)
        message = (f"Saved {plural(counts['sites'], 'organisation')} from the web search for '{query}' to {saved} "
                   f"({plural(len(rows), 'row')}). {counts['with_address']} have a public email address on their "
                   f"own site")
        if counts["unreached"]:
            message += f"; {plural(counts['unreached'], 'site')} could not be opened"
        message += "."
        if counts["skipped_directories"]:
            message += (f" {plural(counts['skipped_directories'], 'directory or social site')} in the results "
                        "were left out.")
        return self.receipt("list_gather", saved, message)

    def gather_mail(self, attempt, args, cancel):
        fastmail = self.flow.fastmail
        if fastmail is None:
            raise ToolError("mail_unavailable", "Fastmail is not connected, so Jarvis cannot list people from mail.")
        people, scanned, more = attempt.run.memo("gathered", lambda: fastmail.people(
            args.query, args.people, args.max_emails, should_stop=lambda: check_turn(cancel)))
        attempt.taint.mark("email")
        check_turn(cancel)
        rows = [{"email": address, "name": info.get("name", ""), "domain": site_domain(address),
                 "emails": str(info.get("count", 0)), "last_email": (info.get("last") or "")[:10]}
                for address, info in sorted(people.items(), key=lambda item: item[1].get("last", ""), reverse=True)]
        if not rows:
            raise ToolError("no_results", f"No {args.people} were found in {plural(scanned, 'email')} that matched.")
        name = args.save_as or f"mail-{args.people}-{slug(args.query) if args.query else 'all'}.csv"
        saved, changed = self.save(attempt, "list_gather", name, MAIL_COLUMNS, rows, cancel)
        if changed:
            return self.receipt("list_gather", saved, changed)
        where = "sent mail" if args.people == "recipients" else "mail"
        message = (f"Saved {plural(len(rows), 'person', 'people')} from {plural(scanned, 'email')} of {where}"
                   + (f" matching '{args.query}'" if args.query else "") + f" to {saved}. "
                   + ("Older matching mail was not scanned." if more else "All matching mail was scanned."))
        return self.receipt("list_gather", saved, message)

    # Step 2: compare
    def compare(self, attempt, args, cancel):
        if args.save_as is not None:
            list_name(args.save_as)
        left, right = read_table(self.root, args.file), read_table(self.root, args.other)
        attempt.taint.mark("list")
        if left.name.casefold() == right.name.casefold():
            raise ToolError("invalid_arguments", "Compare two different lists.")
        header, rows, counts = compare(left, right, args.match_on, args.keep)
        check_turn(cancel)
        label = {"matches": "in", "non_matches": "not-in", "all": "vs"}[args.keep]
        name = args.save_as or f"{stem(left.name)[:50]}-{label}-{stem(right.name)[:50]}.csv"
        saved, changed = self.save(attempt, "list_compare", name, header, rows, cancel)
        if changed:
            return self.receipt("list_compare", saved, changed)
        kept = {"matches": f"Kept the {plural(len(rows), 'row')} that are in {right.name}",
                "non_matches": f"Kept the {plural(len(rows), 'row')} that are not in {right.name}",
                "all": f"Kept all {plural(len(rows), 'row')} with a matched column"}[args.keep]
        message = (f"Compared {left.name} with {right.name} by {args.match_on}: {counts['matched']} matched, "
                   f"{counts['unmatched']} did not")
        if counts["no_key"]:
            message += f", and {plural(counts['no_key'], 'row')} had no {args.match_on} to compare"
        message += f". {kept}, saved to {saved}."
        return self.receipt("list_compare", saved, message)

    # Step 3: write emails
    @batch_limit()
    def write_emails(self, attempt, args, cancel):
        from .outreach import Outreach
        table = read_table(self.root, args.file)
        attempt.taint.mark("list")
        if {"subject", "body"} <= {field.casefold() for field in table.header}:
            raise ToolError("invalid_arguments", f"{table.name} already holds emails. Name the list to write them for.")
        column = email_column(table)
        if column is None:
            raise ToolError("missing_column", f"{table.name} has no email column. Its columns are: "
                            + ", ".join(table.header) + ".")
        if self.flow.runtime is None:
            raise ToolError("model_unavailable", "Writing emails needs the local model.")
        output = emails_file(table.name)
        try:
            done = read_table(self.root, output).rows
        except ToolError as exc:
            if exc.code != "not_found":
                raise
            done = []
        run = attempt.run
        if "batch" in run:
            # Resuming: this run's own rows come from its finished steps, saved to the file or not.
            mine = set(run.get("batch"))
            done = [row for row in done if valid_email(row.get("email", "")) not in mine]
        finished = {valid_email(row.get("email", "")) for row in done}
        names = name_column(table)
        pending = []
        for row in table.rows:
            address = valid_email(row.get(column, ""))
            if address and address not in finished and address not in {item[0] for item in pending}:
                pending.append((address, row))
        wanted = run.memo("batch", lambda: [address for address, _ in pending[:args.limit]])
        batch = [item for item in pending if item[0] in wanted]
        if batch:
            # Ask before the model writes anything: the loop below also records each contact in the ledger.
            artifact = artifacts.table(table.name, ("email", "name"), [
                {"email": address, "name": row.get(names, "") if names else ""} for address, row in batch],
                editable=False)
            changes = self.flow.confirm_write(
                attempt, "list_write_emails",
                f"Write {plural(len(batch), 'email')} for {table.name} and save them to {output}",
                "Contacts:\n" + "\n".join(" | ".join(part for part in (address, row.get(names, "") if names else "")
                                                     if part) for address, row in batch), cancel, artifact=artifact)
            if changes:
                kept = artifacts.revise(artifact, changes)
                stop_hooks.waive(self.root, self.flow.state, attempt.task["id"], table.name,
                                 [address for index, (address, _) in enumerate(batch) if index not in kept])
                batch = [batch[index] for index in kept]
        with self.flow.state.transaction("BEGIN IMMEDIATE") as db:
            self.flow.guard(db, attempt, writes=True)
        outreach, ledger = Outreach(self.flow.config, self.flow.state), Ledger(self.flow.state)
        own = frozenset({list_key(attempt.task["id"], output)})
        written = skipped = failed = 0
        new_rows, stop, steered_from = [], None, 0
        allowed = self.flow.allowed(attempt.task["role"])
        for number, (address, row) in enumerate(batch, 1):
            key = f"email:{address}"
            if key in run:
                new_rows.append(run.get(key))
                written += new_rows[-1]["status"] == WRITTEN
                skipped += new_rows[-1]["status"] != WRITTEN
                continue
            try:
                check_turn(cancel)
            except ToolError as exc:
                stop = exc
                break
            stop = limit_stop()
            if stop is not None:
                break
            if run.take_steering(lambda text: not needs_new_turn(text, allowed)):
                steered_from = steered_from or number
            self.flow.progress(attempt, "list_write_emails", f"Writing email {number} of {len(batch)}")
            organization = (row.get(names, "") if names else "") or site_domain(address)
            self.add_contact(ledger, table.name, address, organization, row)
            try:
                draft = outreach.draft(self.flow.runtime, attempt.task["id"], address, own=own, directions=[
                    *([attempt.guidance] if attempt.guidance else []), *run.steered[-3:]])
            except KeyboardInterrupt:
                stop = ToolError("canceled", "Canceled while writing emails.")
                break
            except JarvisError as exc:
                text = str(exc)
                if text.startswith("Draft blocked by ledger:"):
                    reason = text.split(":", 1)[1].split(".")[0].strip()
                    new_rows.append(run.put(key, {"email": address, "organization": organization, "subject": "",
                                                  "body": "", "status": f"skipped: {reason.replace('_', ' ')}"}))
                    skipped += 1
                    continue
                if any(part in text for part in RETRY_MESSAGES):
                    failed += 1
                    continue
                stop = limit_stop() or ToolError("outreach_setup", text)
                break
            new_rows.append(run.put(key, {"email": address, "organization": organization,
                                          "subject": draft["subject"], "body": draft["body"], "status": WRITTEN}))
            written += 1
        saved = None
        if new_rows:
            saved, _ = self.save(attempt, "list_write_emails", output, EMAIL_COLUMNS, done + new_rows, cancel,
                                 overwrite=True)
        if stop is not None and stop.code == "batch_limit":
            # Earlier rounds of a plan wrote to the same file, so count all of it.
            total = sum(row.get("status") == WRITTEN for row in done + new_rows)
            raise ToolError(stop.code, f"{stop} {output} has {plural(total, 'email')} so far." if total else str(stop))
        if stop is not None:
            raise ToolError(stop.code, f"{stop} {plural(written, 'email')} written before stopping"
                            + (f", saved to {saved}." if saved else "."))
        remaining = len(pending) - written - skipped
        message = f"Wrote {plural(written, 'email')} for {table.name}"
        message += f", saved to {saved}." if saved else "."
        if steered_from:
            message += f" Your new directions were used from email {steered_from} on."
        if skipped:
            message += (f" Skipped {plural(skipped, 'contact')} that the outreach ledger blocks (already contacted, "
                        "opted out or bounced).")
        if failed:
            message += f" The model did not finish {plural(failed, 'email')}; those rows were not saved."
        if remaining > 0:
            message += f" {plural(remaining, 'row')} in {table.name} still {'has' if remaining == 1 else 'have'} no email."
        message += " Nothing was sent."
        return self.receipt("list_write_emails", saved or table.name, message)

    def add_contact(self, ledger, list_file, address, organization, row):
        """Record a listed contact in the outreach ledger, so its checks for prior contact and opt-outs apply."""
        address = email_key(address)
        domain = domain_key(address.partition("@")[2])
        label = " ".join(organization.split())[:120] or domain
        person = " ".join((row.get("name") or "").split())[:120]
        if not person or person == label:
            person = label
        source = f"list {list_file}"
        if row.get("source_url"):
            source = f"{source} / {row['source_url']}"
        role = "General inbox" if email_type(address) == "general" else "Contact"
        project = self.flow.state.project
        with self.flow.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute("INSERT OR IGNORE INTO organizations(project,domain,name,source) VALUES(?,?,?,?)",
                       (project, domain, label, source[:120]))
            db.execute("INSERT OR IGNORE INTO contacts(project,email,domain,name,role,source) VALUES(?,?,?,?,?,?)",
                       (project, address, domain, person, role, source[:120]))

    def refused(self, drafts, own):
        """The drafts, by intent, that the outreach ledger does not allow, and why."""
        ledger = Ledger(self.flow.state)
        with self.flow.state.transaction("BEGIN") as db:
            reasons = {intent: ledger.refusal(db, draft.to, own) for intent, draft in drafts.items()}
        return {intent: reason for intent, reason in reasons.items() if reason}

    # Step 4: Fastmail drafts
    def email_drafts(self, attempt, args, cancel):
        from .tool_flow import provided_intent
        if self.flow.fastmail is None:
            raise ToolError("mail_unavailable", "Fastmail is not connected, so Jarvis cannot save drafts there.")
        table = read_table(self.root, args.file)
        attempt.taint.mark("list")
        fields = {field.casefold(): field for field in table.header}
        if not {"email", "subject", "body"} <= set(fields):
            raise ToolError("missing_column", f"{table.name} needs email, subject and body columns, as made by "
                            "writing emails for a list.")
        status = fields.get("status")
        rows = [row for row in table.rows
                if valid_email(row[fields["email"]]) and row[fields["subject"]].strip() and row[fields["body"]].strip()
                and (status is None or row[status] in {"", WRITTEN})]
        created = replayed = invalid = uncertain = 0
        drafts = []
        for row in rows:
            try:
                draft = row_draft(table, row)
            except ValidationError:
                drafts.append(None)
                continue
            drafts.append((draft, draft_intent(table, draft)))

        def saved(intent):
            return self.flow.recorded_write(attempt.task["id"], provided_intent(intent))

        key = list_key(attempt.task["id"], table.name)
        outreach = OutreachDraft(key, f"list {table.name}"[:120], frozenset({key}))
        # The ledger may have changed since the emails were written.
        left_out = dict(attempt.run.memo("left_out", lambda: self.refused(
            {intent: draft for draft, intent in filter(None, drafts) if not saved(intent)}, outreach.own)))
        # One approval covers the batch, so list exactly the drafts this run will create. A resumed run keeps its
        # batch, including the drafts it already saved, so the approval still covers the same content.
        batch = attempt.run.memo("batch", lambda: [
            intent for _, intent in filter(None, drafts)
            if intent not in left_out and not saved(intent)][:args.limit])
        waiting = [(draft, intent) for draft, intent in filter(None, drafts) if intent in batch]
        fresh, approved = [draft for draft, _ in waiting], {intent: draft for draft, intent in waiting}
        if fresh:
            changes = self.flow.confirm_write(
                attempt, "list_email_drafts",
                f"Save {plural(len(fresh), 'email')} from {table.name} to Fastmail Drafts",
                "\n\n---\n\n".join(f"To: {', '.join(draft.to)}\nSubject: {draft.subject}\n\n{preview(draft.body, 1500)}"
                                    for draft in fresh), cancel,
                content=json.dumps([[draft.to, draft.subject, draft.body] for draft in fresh], ensure_ascii=False),
                artifact=artifacts.emails(fresh))
            if changes:
                approved = {waiting[index][1]: draft
                            for index, draft in artifacts.revise_drafts(fresh, changes).items()}
                stop_hooks.waive(self.root, self.flow.state, attempt.task["id"], table.name,
                                 [draft.to[0] for draft, intent in waiting if intent not in approved])
                batch = [intent for intent in batch if intent in approved]
        for item in drafts:
            if created >= args.limit:
                break
            check_turn(cancel)
            if item is None:
                invalid += 1
                continue
            draft, intent = item
            if intent not in batch and not saved(intent):
                continue
            if intent in batch:
                self.flow.progress(attempt, "list_email_drafts",
                                   f"Saving draft {batch.index(intent) + 1} of {len(batch)}")
            try:
                result, _ = self.flow.write(attempt, "email_draft_create", draft, utf8_bytes(draft.body), None, intent,
                                            cancel=cancel, content=approved.get(intent), outreach=outreach)
            except ContactBlocked as exc:
                left_out[intent] = exc.reason
                continue
            except ToolError as exc:
                if exc.code == "outcome_unknown" and (attempt.run.resumed or intent not in batch):
                    # Jarvis lost track of this one while saving it earlier. Leave it alone and finish the others.
                    uncertain += 1
                    continue
                raise ToolError(exc.code, f"{exc} {plural(created, 'draft')} created before stopping.") from None
            if intent in batch and result != "replayed":
                created += 1
            else:
                replayed += 1
        remaining = len(rows) - created - replayed - invalid - uncertain - len(left_out)
        message = f"Created {plural(created, 'draft')} in Fastmail Drafts from {table.name}."
        if replayed:
            message += f" {plural(replayed, 'email')} {'was' if replayed == 1 else 'were'} already saved as drafts."
        if uncertain:
            message += (f" Jarvis stopped while saving {plural(uncertain, 'draft')}, so check Fastmail Drafts for "
                        f"{'it' if uncertain == 1 else 'them'}.")
        if invalid:
            message += f" {plural(invalid, 'row')} could not be used as an email."
        if left_out:
            message += " " + left_out_note(left_out.values())
        if remaining > 0:
            message += f" {plural(remaining, 'email')} in {table.name} {'is' if remaining == 1 else 'are'} not saved yet."
        message += " Nothing was sent."
        return self.receipt("list_email_drafts", table.name, message)
