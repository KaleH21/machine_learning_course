import { stages } from './stages.mjs';

export function serializeCatalog(catalog) {
  const groups = catalog.groups.map(({ id, title, stage, schedule, skills, sessions, lessons }) => ({
    id, title, stageId: stage.id, schedule, skills, sessions,
    lessons: lessons.map(({ id, code, title, url, sessions, project, outcome }) => ({
      id, code, title, url, sessions, project, outcome,
    })),
  }));
  return { groups, intro: catalog.intro.id, project: catalog.project.id, assessment: catalog.assessment.id };
}

export function restoreCatalog(data) {
  const groups = data.groups.map(({ stageId, lessons, ...fields }) => {
    const group = { ...fields, stage: stages.find(({ id }) => id === stageId) };
    group.lessons = lessons.map((lesson) => ({ ...lesson, group }));
    return group;
  });
  const lessons = groups.flatMap((group) => group.lessons);
  const published = lessons.filter((lesson) => lesson.url);
  return {
    groups, lessons, published,
    intro: published.find(({ id }) => id === data.intro),
    project: published.find(({ id }) => id === data.project),
    assessment: published.find(({ id }) => id === data.assessment),
  };
}
