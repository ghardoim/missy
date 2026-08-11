class NotificationProvider:
    """Contrato para providers externos; o MVP persiste notificações internamente."""

    def send(self, notification):
        raise NotImplementedError


class NullPushProvider(NotificationProvider):
    def send(self, notification):
        return False
