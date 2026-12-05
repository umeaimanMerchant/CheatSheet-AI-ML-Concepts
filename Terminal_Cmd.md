# Terminal basics
are the commands you use to move around, manage files, run programs, and control your computer through text instead of clicking. The commands below work on macOS and Linux. On Windows, use WSL (Windows Subsystem for Linux) to get the same ones.

## 1. Navigation

| Command | What it does |
|---|---|
| `pwd` | Show your current folder |
| `ls` | List files (`ls -la` shows hidden files and details) |
| `cd folder` | Enter a folder |
| `cd ..` | Go up one level |
| `cd ~` | Go to your home folder |

## 2. Files and folders

| Command | What it does |
|---|---|
| `mkdir name` | Create a folder |
| `touch file.txt` | Create an empty file |
| `cp a b` | Copy a to b (`cp -r` for folders) |
| `mv a b` | Move or rename |
| `rm file` | Delete a file (permanent, no trash) |
| `rm -r folder` | Delete a folder and its contents |

## 3. Viewing files

| Command | What it does |
|---|---|
| `cat file` | Print a whole file |
| `head -n 20 file` / `tail -n 20 file` | First or last 20 lines |
| `tail -f file` | Follow a log file live |
| `grep "text" file` | Search inside a file (`grep -r` searches a folder) |

## 4. Running programs

| Command | What it does |
|---|---|
| `python script.py` | Run a script |
| `npm install` / `pip install pkg` | Install packages |
| `command1 && command2` | Run the second only if the first succeeds |
| `command > out.txt` | Save output to a file |
| `command1 \| command2` | Send one command's output into another |
| `Ctrl+C` | Stop a running program |

## 5. Environment

| Command | What it does |
|---|---|
| `export KEY=value` | Set an environment variable (used for API keys) |
| `echo $KEY` | Print a variable |
| `which python` | Show where a program is installed |
| `python -m venv .venv` then `source .venv/bin/activate` | Create and enter an isolated Python environment |

## 6. Permissions and processes

| Command | What it does |
|---|---|
| `chmod +x script.sh` | Make a file executable |
| `sudo command` | Run with admin rights (use carefully) |
| `ps aux` | List running processes |
| `kill PID` | Stop a process by its ID |

## 7. Time-savers

- **Tab** autocompletes file and command names.
- **Up arrow** recalls previous commands.
- **Ctrl+R** searches your command history.
- **`man command`** or **`command --help`** explains any command.
- **`clear`** (or Ctrl+L) clears the screen.

## Safety rules

1. Check `pwd` before running `rm`. Deletion is permanent.
2. Never run `rm -rf` on a path you haven't read carefully.
3. Don't paste commands you don't understand, especially ones with `sudo`.
4. Don't put API keys in files you commit to Git. Use environment variables or a `.env` file listed in `.gitignore`.

## Practice exercise (about 15 minutes)

Create a folder, enter it, create a file, write text into it, search for that text, copy the file, then delete both:

```bash
mkdir practice && cd practice
echo "hello terminal" > note.txt
cat note.txt
grep "hello" note.txt
cp note.txt note_copy.txt
ls
cd .. && rm -r practice
```

When you can do this without looking anything up, you have the terminal basics needed for Stage 1.
