class LayoutParserTool:
    tool_name = 'layout_parser'

    def analyze(self, user_input):
        return {
            'tool_name': self.tool_name,
            'layout_path': getattr(user_input, 'layout_path', None),
            'message': 'Placeholder layout parser tool.',
        }
