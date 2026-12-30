import {PublicReview} from "./PublicReview";
import { Calls } from "./console/Calls";
import { useHashRoute } from "./hooks/useHashRoute";
import { useLang } from "./hooks/useLang";
import { t, type Lang } from "./i18n";
import { Calendar } from "./pages/Calendar";
import { Landing } from "./pages/Landing";
import { Studio } from "./pages/Studio";

function LangSwitch({
  lang,
  onChange,
}: {
  lang: Lang;
  onChange: (l: Lang) => void;
}) {
  return (
    <div
      className="lang-switch"
      role="group"
      aria-label={t(lang, "langSwitchLabel")}
    >
      <button
        type="button"
        className={
          lang === "es"
            ? "lang-switch__btn lang-switch__btn--on"
            : "lang-switch__btn"
        }
        onClick={() => onChange("es")}
      >
        ES
      </button>
      <span aria-hidden="true">|</span>
      <button
        type="button"
        className={
          lang === "en"
            ? "lang-switch__btn lang-switch__btn--on"
            : "lang-switch__btn"
        }
        onClick={() => onChange("en")}
      >
        EN
      </button>
    </div>
  );
}

export function App() {
  const [lang, setLang] = useLang();
  const route = useHashRoute();
  const path=window.location.pathname;
  if(/^\/r\/[a-zA-Z0-9_-]{43}$/.test(path)) return <div className="app-shell"><LangSwitch lang={lang} onChange={setLang}/><PublicReview lang={lang} path={path}/></div>;

  return (
    <div
      className={
        import.meta.env.DEV && route === "calendar"
          ? "app-shell app-shell--wide"
          : "app-shell"
      }
    >
      <header className="site-header">
        <div className="site-header__brand">
          <span className="site-header__name">{t(lang, "productName")}</span>
          <span className="site-header__clinic">{t(lang, "clinicName")}</span>
        </div>
        <nav className="site-nav" aria-label={t(lang, "navLanding")}>
          {import.meta.env.DEV && (
            <>
              <a
                aria-current={route === "overview" ? "page" : undefined}
                className="nav-link"
                href="#/overview"
              >
                {lang === "es" ? "Resumen" : "Overview"}
              </a>
              <a
                aria-current={route.startsWith("calls") ? "page" : undefined}
                className="nav-link"
                href="#/calls"
              >
                {lang === "es" ? "Llamadas" : "Calls"}
              </a>
            </>
          )}
          <a
            href="#/"
            className={
              route === "landing" ? "nav-link nav-link--active" : "nav-link"
            }
          >
            {t(lang, "navLanding")}
          </a>
          <a
            href="#/studio"
            className={
              route === "studio" ? "nav-link nav-link--active" : "nav-link"
            }
          >
            {t(lang, "navStudio")}
          </a>
          {import.meta.env.DEV ? (
            <a
              href="#/calendar"
              className={
                route === "calendar" ? "nav-link nav-link--active" : "nav-link"
              }
            >
              {t(lang, "navCalendar")}
            </a>
          ) : null}
        </nav>
        <LangSwitch lang={lang} onChange={setLang} />
      </header>

      {import.meta.env.DEV &&
      (route === "overview" || route.startsWith("calls")) ? (
        <Calls key={route} route={route} lang={lang} />
      ) : import.meta.env.DEV && route === "calendar" ? (
        <Calendar lang={lang} />
      ) : route === "studio" ? (
        <Studio lang={lang} />
      ) : (
        <Landing lang={lang} />
      )}
    </div>
  );
}
