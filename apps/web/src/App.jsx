import { useState } from "react";

const navigation = [
  ["⌂", "Home"], ["✳", "Chat"], ["◷", "History"], ["⌘", "Codework"],
  ["◇", "Discover"], ["▣", "Projects"], ["◎", "Agents"], ["✧", "Memory"]
];

const starters = [
  ["✦", "Think something through", "Explore an idea step by step"],
  ["⌘", "Build something", "Plan or write code with MiniGPT"],
  ["⌕", "Research a topic", "Find and organize useful information"]
];

export default function App() {
  const [active, setActive] = useState("Home");
  const [prompt, setPrompt] = useState("");
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [messages, setMessages] = useState([]);

  function sendMessage(event) {
    event.preventDefault();
    const text = prompt.trim();
    if (!text) return;
    setMessages((items) => [...items, { role: "user", text }]);
    setPrompt("");
    setActive("Chat");
  }

  return (
    <main className="app-shell">
      {drawerOpen && <button className="scrim" aria-label="Close navigation" onClick={() => setDrawerOpen(false)} />}
      <aside className={`sidebar ${drawerOpen ? "sidebar-open" : ""}`}>
        <div className="brand-row">
          <div className="brand-mark">m</div>
          <span className="brand-name">mini<span>gpt</span></span>
          <button className="icon-button close-drawer" onClick={() => setDrawerOpen(false)} aria-label="Close menu">×</button>
        </div>
        <button className="new-chat" onClick={() => { setMessages([]); setActive("Chat"); setDrawerOpen(false); }}>
          <span>＋</span> New chat
        </button>
        <div className="nav-label">WORKSPACE</div>
        <nav className="nav-list" aria-label="Main navigation">
          {navigation.map(([icon, label]) => (
            <button key={label} className={`nav-item ${active === label ? "active" : ""}`}
              onClick={() => { setActive(label); setDrawerOpen(false); }}>
              <span className="nav-icon">{icon}</span><span>{label}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="plan-card"><div className="plan-orb">✦</div><div><strong>MiniGPT Alpha</strong><small>Early preview</small></div></div>
          <button className="profile-row"><div className="avatar">M</div><span><strong>Your workspace</strong><small>Local preview</small></span><span className="more">···</span></button>
        </div>
      </aside>

      <section className="main-panel">
        <header className="topbar">
          <button className="icon-button menu-button" aria-label="Open navigation" onClick={() => setDrawerOpen(true)}>☰</button>
          <div className="breadcrumb"><span>Workspace</span><b>/</b><strong>{active}</strong></div>
          <button className="model-pill"><span className="status-dot" /> MiniGPT <span className="chevron">⌄</span></button>
        </header>

        <div className="content">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-symbol"><span>✳</span></div>
              <div className="eyebrow">YOUR AI WORKSPACE</div>
              <h1>What are we<br className="mobile-break" /> thinking <em>today?</em></h1>
              <p className="welcome-copy">A little space for big ideas. Ask, explore, create<br className="desktop-break" /> and build with MiniGPT.</p>
              <form className="composer" onSubmit={sendMessage}>
                <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)}
                  onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(e); } }}
                  placeholder="Message MiniGPT..." rows={2} aria-label="Message MiniGPT" />
                <div className="composer-actions">
                  <div className="composer-tools"><button type="button" className="tool-button" title="Attachments coming soon">＋ <span>Attach</span></button><button type="button" className="tool-button research-tool">✧ <span>Research</span></button></div>
                  <button className="send-button" type="submit" disabled={!prompt.trim()} aria-label="Send message">↑</button>
                </div>
              </form>
              <div className="starter-grid">
                {starters.map(([icon, title, description]) => (
                  <button className="starter-card" key={title} onClick={() => setPrompt(title + ": ")}>
                    <span className="starter-icon">{icon}</span><strong>{title}</strong><small>{description}</small><span className="card-arrow">↗</span>
                  </button>
                ))}
              </div>
              <div className="preview-note"><span className="status-dot" /> Interface preview · AI responses are not connected yet</div>
            </div>
          ) : (
            <div className="conversation">
              <div className="conversation-heading"><span className="eyebrow">CURRENT CONVERSATION</span><h2>Let's work on it.</h2></div>
              {messages.map((message, index) => <div className="message user-message" key={index}><div className="avatar">M</div><p>{message.text}</p></div>)}
              <div className="coming-soon"><span className="welcome-symbol small">✳</span><strong>MiniGPT is taking shape.</strong><p>The chat interface is ready. Connect the model API to enable AI responses.</p></div>
              <form className="composer bottom-composer" onSubmit={sendMessage}>
                <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder="Message MiniGPT..." rows={2} aria-label="Message MiniGPT" />
                <div className="composer-actions"><div className="composer-tools"><button type="button" className="tool-button">＋ <span>Attach</span></button></div><button className="send-button" type="submit" disabled={!prompt.trim()} aria-label="Send message">↑</button></div>
              </form>
            </div>
          )}
        </div>
        <footer className="footer"><span>MiniGPT</span><span>Built for curiosity <b>✳</b></span></footer>
      </section>
    </main>
  );
}
